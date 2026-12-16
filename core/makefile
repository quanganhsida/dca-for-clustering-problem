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

run-iris: prepare-iris solve-iris-kmeans solve-iris-dca1 solve-iris-dca2 plot-iris-convergence plot-iris-clusters

# =============================================================================================================================================

prepare-vote:
	python3 -m sample.prepare_data \
		--dataset=vote

# =============================================================================================================================================

solve-vote-kmeans:
	mkdir -p ../data/log/vote/
	python3 main.py \
		--instance_file=../data/instance/vote.json \
		--solver=kmeans \
		--seed=0 \
		--solution_dir=../data/solution 2>&1 | tee ../data/log/vote/vote_kmeans_seed0.log

# =============================================================================================================================================

solve-vote-dca1:
	mkdir -p ../data/log/vote/
	python3 main.py \
		--instance_file=../data/instance/vote.json \
		--solver=dca1 \
		--seed=0 \
		--epsilon=1e-6 \
		--solution_dir=../data/solution 2>&1 | tee ../data/log/vote/vote_dca1_seed0.log

# =============================================================================================================================================

solve-vote-dca2:
	mkdir -p ../data/log/vote/
	python3 main.py \
		--instance_file=../data/instance/vote.json \
		--solver=dca2 \
		--seed=0 \
		--epsilon=1e-6 \
		--q=2 \
		--solution_dir=../data/solution 2>&1 | tee ../data/log/vote/vote_dca2_seed0.log

# =============================================================================================================================================

plot-vote-convergence:
	python3 -m scenario.plot.plot_result \
		--instance_file=../data/instance/vote.json \
		--solution_dir=../data/solution \
		--seed=0 \
		--plot_type=convergence \
		--figure_dir=../data/figure

# =============================================================================================================================================

plot-vote-clusters:
	python3 -m scenario.plot.plot_result \
		--instance_file=../data/instance/vote.json \
		--solution_dir=../data/solution \
		--seed=0 \
		--plot_type=clusters \
		--figure_dir=../data/figure

# =============================================================================================================================================

run-vote: prepare-vote solve-vote-kmeans solve-vote-dca1 solve-vote-dca2 plot-vote-convergence plot-vote-clusters

# =============================================================================================================================================

prepare-adn:
	python3 -m sample.prepare_data \
		--dataset=adn

# =============================================================================================================================================

solve-adn-kmeans:
	mkdir -p ../data/log/adn/
	python3 main.py \
		--instance_file=../data/instance/adn.json \
		--solver=kmeans \
		--seed=0 \
		--solution_dir=../data/solution 2>&1 | tee ../data/log/adn/adn_kmeans_seed0.log

# =============================================================================================================================================

solve-adn-dca1:
	mkdir -p ../data/log/adn/
	python3 main.py \
		--instance_file=../data/instance/adn.json \
		--solver=dca1 \
		--seed=0 \
		--epsilon=1e-6 \
		--solution_dir=../data/solution 2>&1 | tee ../data/log/adn/adn_dca1_seed0.log

# =============================================================================================================================================

solve-adn-dca2:
	mkdir -p ../data/log/adn/
	python3 main.py \
		--instance_file=../data/instance/adn.json \
		--solver=dca2 \
		--seed=0 \
		--epsilon=1e-6 \
		--q=2 \
		--solution_dir=../data/solution 2>&1 | tee ../data/log/adn/adn_dca2_seed0.log

# =============================================================================================================================================

plot-adn-convergence:
	python3 -m scenario.plot.plot_result \
		--instance_file=../data/instance/adn.json \
		--solution_dir=../data/solution \
		--seed=0 \
		--plot_type=convergence \
		--figure_dir=../data/figure

# =============================================================================================================================================

plot-adn-clusters:
	python3 -m scenario.plot.plot_result \
		--instance_file=../data/instance/adn.json \
		--solution_dir=../data/solution \
		--seed=0 \
		--plot_type=clusters \
		--figure_dir=../data/figure

# =============================================================================================================================================

run-adn: prepare-adn solve-adn-kmeans solve-adn-dca1 solve-adn-dca2 plot-adn-convergence plot-adn-clusters

# =============================================================================================================================================

compare:
	mkdir -p ../data/comparison
	python3 -m scenario.compare.compare_solutions \
		--instance_dir=../data/instance \
		--datasets iris vote adn \
		--solution_dir=../data/solution \
		--seed=0 \
		--comparison_dir=../data/comparison

# =============================================================================================================================================

plot-table:
	python3 -m scenario.plot.plot_table_comparison \
		--table_csv=../data/comparison/comparison_table.csv \
		--figure_file=../data/figure/comparison_table.pdf

# =============================================================================================================================================

run-all: run-iris run-vote run-adn compare plot-table
