gen-toy:
	python3 -m sample.gen_instance

# =============================================================================================================================================

prepare-iris:
	python3 -m sample.prepare_data \
		--dataset=iris

# =============================================================================================================================================

solve-iris-kmeans:
	mkdir -p ../data/log/iris/
	python3 main.py \
		--instance_file=../data/instance/iris.json \
		--solver=kmeans \
		--seed=0 \
		--solution_dir=../data/solution 2>&1 | tee ../data/log/iris/iris_kmeans_seed0.log

# =============================================================================================================================================

solve-iris-dca1:
	mkdir -p ../data/log/iris/
	python3 main.py \
		--instance_file=../data/instance/iris.json \
		--solver=dca1 \
		--seed=0 \
		--epsilon=1e-6 \
		--solution_dir=../data/solution 2>&1 | tee ../data/log/iris/iris_dca1_seed0.log

# =============================================================================================================================================

solve-iris-dca2:
	mkdir -p ../data/log/iris/
	python3 main.py \
		--instance_file=../data/instance/iris.json \
		--solver=dca2 \
		--seed=0 \
		--epsilon=1e-6 \
		--q=2 \
		--solution_dir=../data/solution 2>&1 | tee ../data/log/iris/iris_dca2_seed0.log

# =============================================================================================================================================

compare-iris:
	mkdir -p ../data/log/iris/
	python3 -m scenario.compare.compare_solutions \
		--instance_file=../data/instance/iris.json \
		--solution_dir=../data/solution \
		--seed=0 \
		--comparison_dir=../data/comparison

# =============================================================================================================================================

plot-iris-table:
	python3 -m scenario.plot.plot_table_comparison \
		--table_csv=../data/comparison/comparison_table.csv
		--table_csv=../data/figure/iris/comparison_table.pdf

# =============================================================================================================================================

plot-iris-convergence:
	python3 -m scenario.plot.plot_result \
		--instance_file=../data/instance/iris.json \
		--solution_dir=../data/solution \
		--seed=0 \
		--plot_type=convergence \
		--figure_dir=../data/figure

# =============================================================================================================================================

plot-iris-clusters:
	python3 -m scenario.plot.plot_result \
		--instance_file=../data/instance/iris.json \
		--solution_dir=../data/solution \
		--seed=0 \
		--plot_type=clusters \
		--figure_dir=../data/figure

# =============================================================================================================================================

run-iris: prepare-iris solve-iris-kmeans solve-iris-dca1 solve-iris-dca2 compare-iris plot-iris-table plot-iris-convergence plot-iris-clusters
