"""Merge the pieces into results/DriftDiffusion/law_fit.json (run after law_fit.py, tokens.py, teacher.py, extra.py,
holdout.py, storage_mc.py, units.py, sim_adam.py)."""
import json, numpy as np
O = "/home/ubuntu/studies/weight-genealogy-20261205/results/DriftDiffusion/"
L = json.load(open(O + "law_fit.json")); T = json.load(open(O + "token_fit.json")); TF = json.load(open(O + "teacher_factor.json"))
H = json.load(open(O + "g31_holdout.json")); E = json.load(open(O + "extra_checks.json")); A9 = json.load(open(O + "a9_storage_replay.json"))
U = json.load(open(O + "units_check.json")); S = json.load(open(O + "sim_adam.json"))
simA = [r for r in S["A"] if r["quantity"] in ("msd", "inner") and r["closed_form"] > 0]
simB = [r for r in S["B"] if r["quantity"] in ("msd", "inner")]
rel = lambda rs, key: [abs(r[key] / r["closed_form"] - 1) for r in rs]
tok = [r for r in S["A"] if r["quantity"] == "token_estimator"]
L["simulation"] = {
    "A_constant_mean_gradient": {"n_checks": len(simA), "max_rel_err_physical": max(rel(simA, "sim_physical")), "median_rel_err_physical": float(np.median(rel(simA, "sim_physical"))),
                                 "max_rel_err_stored_bf16": max(rel(simA, "sim_stored_bf16")), "median_rel_err_stored_bf16": float(np.median(rel(simA, "sim_stored_bf16"))),
                                 "token_estimator_on_stored": [dict(band=r["band"], shape=r["shape"], true=r["true"], pred=r["pred"]) for r in tok]},
    "B_decorrelating_mean_gradient": {"n_checks": len(simB), "max_rel_err_physical": max(rel(simB, "sim_physical")), "max_rel_err_stored_bf16": max(rel(simB, "sim_stored_bf16")),
                                      "M3_fit_on_stored": [r for r in S["B"] if r["quantity"] == "M3_fit_on_stored"]}}
L["held_out_G31_middle_run"] = H
L["A9_chain"] = E["A9_chain"]; L["A9_storage_replay"] = {b: {m: {k: A9[b][m][k] for k in ("heldout_flip_mae", "physical_increment_ratio", "stored_over_physical")} for m in ("restart", "continue")} for b in A9}
L["units_check"] = U
up = L["bands"]["upper"]["models"]["M3_shared_path_H"]; lo = L["bands"]["lower"]["models"]["M3_shared_path_H"]
tu = TF["bands"]["upper"]
L["three_line_law"] = {
    "1_size": {"statement": "MSD (squared displacement per coordinate, absolute units, 2-D layer tensors) = sum over streams of k_capability * tokens; AdamW reading MSD = kappa * sum lr_t^2",
               "rates_1e-11_per_Mtok": {k: v * 1e11 for k, v in T["summary"]["all"]["capability_rate_MSD_per_Mtok"].items()},
               "checks": {k: T["accuracy"][k] for k in ("all/E1_per_capability", "all/E2_same_stream_other_hub", "all/MIX_additive_capability_rates", "q0/MIX_additive_capability_rates", "all/A9_cumulative_linear", "all/MIX_if_agentic_were_ordinary")}},
    "2_overlap": {"statement": "||D(T)||^2 = c T^(2H); <D(Ti),D(Tj)> = rho c (Ti^2H + Tj^2H - |Ti-Tj|^2H)/2 for two runs of the same text from the same start",
                  "upper_half": up, "lower_half": lo, "held_out": {b: {"pred": H[b]["pred"], "meas": H[b]["meas"]} for b in ("lower", "upper")},
                  "G12_same_stream_across_hubs_over_lambda": [float(m / tu["coef"]["lambda_cross_hub"]["est"]) for m in tu["cross_hub_same_stream_test"]["meas"]],
                  "A9_H_from_stored_cos12_NOT_A_CHECK_continued_run": E["A9_chain"]["all"]["H_from_cos12_if_stationary"]},
    "3_direction": {"statement": "cos of two stages from one parent = a0 + aT[same teacher] + aC[same capability]; across parents times lambda; same stream adds a stream-specific term",
                    "upper_half": tu["coef"], "cross_hub_12_pairs_rms_err": tu["cross_hub_test_non_same_stream"]["rms_err"],
                    "same_stream_additive_pred_vs_meas": tu["cross_hub_same_stream_test"],
                    "classifier": {b: {s: {"accuracy": TF["classifier"]["bands"][b][s]["accuracy"], "n": TF["classifier"]["bands"][b][s]["n"]} for s in TF["classifier"]["bands"][b]} for b in TF["classifier"]["bands"]}}}
L["item3_gpt_oss"] = E["item3_gpt_oss_d13727_5ea7dc"]; L["item3_gpt_oss"]["embed_over_matrix_O21"] = [r for r in E["embed_over_matrix"] if r["family"] == "O21"]
json.dump(L, open(O + "law_fit.json", "w"), indent=1, default=float)
print(json.dumps(L["simulation"], indent=1, default=float)[:3000])
