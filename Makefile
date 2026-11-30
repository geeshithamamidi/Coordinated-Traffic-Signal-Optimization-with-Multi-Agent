.PHONY: report clean-report results curves curves-single curves-grid4x4

CURVE_METHODS := ql dqn ippo shared_ppo
GRID_CURVE_METHODS := $(CURVE_METHODS) coordinated_ppo obs_only reward_only

report:
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

clean-report:
	cd report && latexmk -C main.tex

curves-single:
	python scripts/plot_train_curves.py --scenario single --method $(CURVE_METHODS)

curves-grid4x4:
	python scripts/plot_train_curves.py --scenario grid4x4 --method $(GRID_CURVE_METHODS)

curves: curves-single curves-grid4x4

results: curves
	python scripts/aggregate_results.py --scenario single grid4x4
	python scripts/ablation_table.py
	python scripts/robustness_figures.py
	python scripts/sample_efficiency.py
