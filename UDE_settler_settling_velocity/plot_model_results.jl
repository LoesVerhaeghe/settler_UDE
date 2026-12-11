## ##############################################################################################################
# Settler UDE: BD-type 30-layer batch settler where the SETTLING VELOCITY function is replaced by a NN.
#   v(X) = v0 * NN(X / X_scale),  NN output in (0,1) via sigmoid  ->  0 < v(X) < v0
#   Gravitational flux: J(X) = v(X) * X   (Godunov flux limitation kept, but the flux maximum is found numerically)
#   The mechanistic compression term (compression_reference) is kept unchanged.
# Optimization workflow mirrors the ASM hybrid UDE script:
#   - parameter transform / back-transform
#   - Adam schedule (n_epochs, l_cutoff, batchsize, optimizer)
#   - minibatching (shuffled DataLoader over settling experiments)
#   - early stopping in a callback, intermediate saving, loss CSV
#   - ForwardDiff (PolyesterForwardDiff) gradients through the ODE solver
#   - validate mode: load params, simulate, plot, save, stop
## ##############################################################################################################

using CSV
using DataFrames
using DifferentialEquations
using Plots
using Printf
using Statistics
using Random
using JLD2

using Lux
using NNlib: sigmoid
using ComponentArrays

using Zygote
using MLUtils
using Optimization
using OptimizationOptimisers
using ForwardDiff
using PolyesterForwardDiff
using DifferentiationInterface


# get project path
path_project = abspath(pwd())


## ##############################################################################################################
@info "Loading settings"
#################################################################################################################

# File paths for saving
run_name = "epoch500_results"

reference_file = joinpath(path_project, "output/BD_settler_reference_train.jld2")   # contains X_inits, Y_refs, t_refs
reference_file_test = joinpath(path_project, "output/BD_settler_reference_test.jld2")   # contains X_inits_test, Y_refs_test, t_refs_test

# # Start training from these params (last existing file wins)
training_params_file = [
    joinpath(path_project, "results/settler_ude_velocity_finetune/optim1_iter_400.jld2")
]

# Solver tolerances used inside the loss
solver_reltol = 1e-4
solver_abstol = 1e-3

# Scaling of NN input and of the loss
X_scale = 8000.0

# Settler parameters (west default)
# v0 is also the upper bound of the NN velocity. v0 and r_v are used in the mechanistic compression function
# and for the Vesilind reference curve in the plots (the NN velocity itself does not use r_v).
v0 = 250.0               # m/d max practical settling velocity
r_v = 0.000576           # m3/g hindered settling parameter
total_height = 0.28      # m column height
C_min = 0.0              # g/m3
C_max = 20000.0          # g/m3

# Compression parameters (mechanistic, NOT trained)
alpha = 0.5              # m2/s2
Rhos = 1050000.0         # g/m3
Rhof = 998000.0          # g/m3
X_crit = 10000.0          # g/m3  (check: must match the value used to generate the reference data)
g = 73231257600.0        # m/d2

par_settler = [v0, r_v, total_height, C_min, C_max, alpha, Rhos, Rhof, X_crit, g]

# Concentration grid used to locate the maximum of the (NN) settling flux for the Godunov flux
n_flux_grid = 200
C_grid = collect(range(C_min, C_max; length = n_flux_grid))

## ##############################################################################################################
@info "Defining the model"
#################################################################################################################

# Neural network: concentration -> (normalised) settling velocity v/v0 in (0,1)
NNmodel = Lux.Chain(
    Lux.Dense(1, 16, tanh),
    Lux.Dense(16, 4, tanh),
    Lux.Dense(4, 1, sigmoid), # bounded, non-negative velocity
)
rng = Random.Xoshiro(42)
p_NN_init, st_NN = Lux.setup(rng, NNmodel)
p_NN_init = Float64.(ComponentArray(p_NN_init))
p_ax = getaxes(p_NN_init)   # needed to rebuild the ComponentArray from the plain optimisation vector

struct SettlerNNParams{P,N,S,M}
    settler::P
    p_NN::N
    st_NN::S
    NNmodel::M
    X_scale::Float64
end

# Settling velocity for all concentrations in one NN call (features x batch = 1 x n)
function velocity_nn(X::AbstractVector, p_NN, st_NN, NNmodel, X_scale, v_scale)
    pred, _ = NNmodel(reshape(X ./ X_scale, 1, :), p_NN, st_NN)
    return v_scale .* vec(pred)
end

# Original mechanistic compression function
function compression_reference(X, alpha, Rhos, Rhof, v0, r_v, X_crit, g)
    if X < X_crit
        return zero(X)
    else
        return alpha * (24 * 3600)^2 * Rhos * v0 *
            (exp(-r_v * X) - exp(-r_v * X_crit)) /
            (-r_v * g * (Rhos - Rhof))
    end
end

function batch_settler_ude_equations!(dy, y, par, t)
    v0, r_v, total_height, C_min, C_max, alpha, Rhos, Rhof, X_crit, g = par.settler

    nr_of_layers = 30
    h = total_height / nr_of_layers

    # Element type must cover both states and (possibly dual) NN parameters
    T = promote_type(eltype(y), eltype(par.p_NN))
    J_G = zeros(T, nr_of_layers+4) # gravitational settling flux with Godunov constraints
    D_comp = zeros(T, nr_of_layers+4) # primitive of the compression

    # NN settling flux for every layer: J = v_NN(X) * X
    v_layers = velocity_nn(y, par.p_NN, par.st_NN, par.NNmodel, par.X_scale, v0)
    J_G_Help = v_layers .* y

    # Maximum of the NN flux, found on a concentration grid (replaces the analytical 1/r_v of Vesilind)
    v_grid = velocity_nn(C_grid, par.p_NN, par.st_NN, par.NNmodel, par.X_scale, v0)
    F_grid = v_grid .* C_grid
    i_max = argmax(F_grid)
    C_fbk_max = C_grid[i_max]
    Fbk_max = F_grid[i_max]

    # Godunov flux limitation
    for i in 1:nr_of_layers+3
        if y[i] < y[i+1]
            J_G[i] = min(J_G_Help[i], J_G_Help[i+1])
        elseif (C_fbk_max - y[i]) * (C_fbk_max - y[i+1]) < 0
            J_G[i] = Fbk_max
        else
            J_G[i] = max(J_G_Help[i], J_G_Help[i+1])
        end
    end

    # Primitive of compression per layer (mechanistic)
    for i in 1:nr_of_layers+4
        D_comp[i] = compression_reference(y[i], alpha, Rhos, Rhof, v0, r_v, X_crit, g)
    end

    # --- Closed batch boundaries ---
    # No settling flux through the top and bottom of the physical column
    J_G[2]              = 0.0   # between layer 2 (effluent) and layer 3 (top)
    J_G[nr_of_layers+2] = 0.0   # between layer 32 (bottom) and layer 33 (underflow)

    # No compression flux through the boundaries (zero gradient)
    D_comp[2]              = D_comp[3]
    D_comp[nr_of_layers+3] = D_comp[nr_of_layers+2]

    dy .= 0.0

    # Suspended solids (TSS)
    # 4 extra layers: 2 in effluent zone + 2 in underflow zone (no dynamics in a batch test)
    dy[1] = 0
    dy[2] = 0
    # Layers in the settler
    for i in 3:nr_of_layers+2
        dy[i] = (1/h) * (J_G[i-1] - J_G[i] + (1/h) * (D_comp[i+1] + D_comp[i-1] - 2*D_comp[i]))
    end
    dy[nr_of_layers+3] = 0
    dy[nr_of_layers+4] = 0
    return nothing
end

## ##############################################################################################################
@info "Loading reference data"
#################################################################################################################

# X_inits: initial MLSS per experiment, Y_refs: 34 x nt matrices, t_refs: time vectors [d]
@load reference_file X_inits Y_refs t_refs
n_exp = length(X_inits)
all_idx = collect(1:n_exp)

@printf "\tNumber of settling experiments:\t%d\n" n_exp
println("\tX init of settling experiments:\t", X_inits)

# Base problem (Float64). Everything below is built via remake from this one.
tspan_full = (0.0, maximum(last.(t_refs)))
prob_optim = ODEProblem(
    batch_settler_ude_equations!,
    [zeros(2); fill(X_inits[1], 30); zeros(2)],
    tspan_full,
    SettlerNNParams(par_settler, p_NN_init, st_NN, NNmodel, X_scale),
)

# Parameter transforms. Only NN weights are tuned -> identity.
parameter_transform(x) = copy(x)
parameter_back_transform(x) = copy(x)

# Simulate one settling experiment with NN parameters x (already back-transformed)
function simulate_experiment(x, prob, X0, t)
    T = eltype(x)
    par = prob.p
    par_new = SettlerNNParams(par.settler, ComponentArray(x, p_ax), par.st_NN, par.NNmodel, par.X_scale)
    newprob = remake(prob; u0 = [zeros(2); fill(T(X0), 30); zeros(2)], tspan = (first(t), last(t)), p = par_new)
    return solve(
        newprob,
        Tsit5();
        saveat = 1/14400,
        reltol = solver_reltol,
        abstol = solver_abstol,
        maxiters = 10^6,
        verbose = DEVerbosity(SciMLLogging.None()),
    )
end

# Loss: mean over the experiments in idx of the scaled mean squared error of all layer profiles
function loss(x::AbstractVector, idx::AbstractVector{<:Integer})
    xp = parameter_back_transform(x)
    total = zero(eltype(x))
    for j in idx
        sol = simulate_experiment(xp, prob_optim, X_inits[j], t_refs[j])
        if !SciMLBase.successful_retcode(sol)
            println("Loss = Inf: experiment $j failed with retcode $(sol.retcode)")
            return convert(eltype(x), Inf)
        end

        pred = hcat(sol.(t_refs[j])...)
        if size(pred, 2) != length(t_refs[j])
            println("Loss = Inf: experiment $j returned $(size(pred, 2)) sampled time points, expected $(length(t_refs[j]))")
            return convert(eltype(x), Inf)
        end
        if !all(isfinite, pred)
            println("Loss = Inf: experiment $j contains NaN or Inf in the solution")
            return convert(eltype(x), Inf)
        end
        err = (pred .- Y_refs[j]) ./ X_scale
        if !all(isfinite, err)
            println("Loss = Inf: experiment $j has NaN or Inf in the scaled errors")
            return convert(eltype(x), Inf)
        end
        total += sum(abs2, err) / length(Y_refs[j])
    end
    return total / length(idx)
end
evaluate_loss(x, idx = all_idx) = loss(x, idx) # for evaluation use all experiments

# Plot reference vs prediction for all experiments
function plot_fit(x, plot_title)
    xp = parameter_back_transform(x)
    nc = ceil(Int, sqrt(n_exp))
    nr = cld(n_exp, nc)
    pl = plot(layout = (nr, nc), size = (350 * nc, 300 * nr), legend = false, plot_title = plot_title)
    for j in 1:n_exp
        sol = simulate_experiment(xp, prob_optim, X_inits[j], t_refs[j])
        pred = hcat(sol.(t_refs[j])...)
        plot!(pl[j], t_refs[j] .* 1440, pred[[3:4:32; 32], :]'; color = :red, title = "X₀ = $(X_inits[j])",
              xlabel = "Time [min]", ylabel = "TSS [g/m³]")
        plot!(pl[j], t_refs[j] .* 1440, Array(Y_refs[j][[3:4:32; 32], :])'; color = :black, linestyle = :dot, alpha = 1)
    end
    return pl
end

# Plot the learned velocity / flux against the mechanistic Vesilind function
function plot_velocity(x, filename; title_suffix = "")
    xp = parameter_back_transform(x)
    Xv = collect(range(0.0, C_max; length = 500))
    v_nn = velocity_nn(Xv, ComponentArray(xp, p_ax), st_NN, NNmodel, X_scale, v0)
    v_ref = v0 .* exp.(-r_v .* Xv)
    p1 = plot(Xv, v_ref; label = "Vesilind", color = :black, linestyle = :dot, linewidth = 2.5,
              xlabel = "TSS concentration X [g/m³]", ylabel = "Settling velocity [m/d]",
              title = "Velocity $(title_suffix)")
    plot!(p1, Xv, v_nn; label = "NN", color = :red, linewidth = 2.5)
    p2 = plot(Xv, v_ref .* Xv; label = "Vesilind", color = :black, linestyle = :dot, linewidth = 2.5,
              xlabel = "TSS concentration X [g/m³]", ylabel = "Settling flux [g/m²/d]",
              title = "Flux $(title_suffix)")
    plot!(p2, Xv, v_nn .* Xv; label = "NN", color = :red, linewidth = 2.5)
    pl = plot(p1, p2; layout = (1, 2), size = (1000, 400))
    savefig(pl, filename)
    return pl
end

function save_test_predictions(x, output_prefix)
    isempty(reference_file_test) && return
    @load reference_file_test X_inits_test Y_refs_test t_refs_test
    n_exp_test = length(X_inits_test)
    # Store predictions for each test experiment
    test_preds = Vector{Matrix{Float64}}(undef, n_exp_test)

    nc_test = ceil(Int, sqrt(length(X_inits_test)))
    nr_test = cld(length(X_inits_test), nc_test)
    pl_test = plot(
        layout = (nr_test, nc_test),
        size = (350 * nc_test, 300 * nr_test),
        legend = false,
        plot_title = "Held-out predictions",
    )
    for j in 1:n_exp_test
        sol = simulate_experiment(x, prob_optim, X_inits_test[j], t_refs_test[j])
        pred = hcat(sol.(t_refs_test[j])...)
        test_preds[j] = pred
        plot!(pl_test[j], t_refs_test[j] .* 1440, pred[[3:4:32; 32], :]'; color = :red, title = "X₀ = $(X_inits_test[j])",
              xlabel = "Time [min]", ylabel = "TSS [g/m³]")
        plot!(pl_test[j], t_refs_test[j] .* 1440, Array(Y_refs_test[j][[3:4:32; 32], :])'; color = :black, linestyle = :dot, alpha = 1)
    end

    test_save = joinpath(path_project, "results", "$(output_prefix)/test_predictions.jld2")
    save(
        test_save,
        "X_inits", X_inits_test,
        "t", t_refs_test,
        "Y_pred", test_preds,
        "param_opt", x,
    )
    savefig(pl_test, joinpath(path_project, "results", "$(output_prefix)/test_fit.png"))
    @info "Saved held-out predictions" test_save
end

# Initial parameters (default NN, optionally overwritten by files)
params = Vector{Float64}(p_NN_init)

for pfile in training_params_file
    if isfile(pfile)
        global params = Vector{Float64}(load(pfile)["param_opt"])
        @info "Loaded initial parameters" file = abspath(pfile)
    else
        @warn "Parameter file not found, ignoring" file = abspath(pfile)
    end
end
length(params) == length(p_NN_init) || error("Loaded parameter vector has the wrong length")

params_transformed = parameter_transform(params)

epoch_loss = evaluate_loss(params_transformed)
@printf "Loss on train data: %g\n" epoch_loss

mkpath(joinpath(path_project, "results", run_name))
pl = plot_fit(params_transformed, "Train data fit")
savefig(pl, joinpath(path_project, "results/$(run_name)", "train_fit.png"))
plot_velocity(params_transformed,
    joinpath(path_project, "results/$(run_name)", "fct_fit.png");
    title_suffix = " ")

save_test_predictions(params_transformed, run_name)