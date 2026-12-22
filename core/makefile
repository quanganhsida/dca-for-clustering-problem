gen-toy:
	python3 -m sample.gen_instance

# =============================================================================================================================================

prepare-iris:
	python3 -m sample.prepare_data

# =============================================================================================================================================

solve-iris-kmeans:
	mkdir -p ../data/log/iris/
	python3 main.py \
		--instance_file=../data/instance/iris.json 2>&1 | tee ../data/log/iris/iris_kmeans_seed0.log

# =============================================================================================================================================

solve-iris-dca1:
	mkdir -p ../data/log/iris/
	python3 main.py \
		--instance_file=../data/instance/iris.json \
		--solver=dca1 2>&1 | tee ../data/log/iris/iris_dca1_seed0.log

# =============================================================================================================================================

solve-iris-dca2:
	mkdir -p ../data/log/iris/
	python3 main.py \
		--instance_file=../data/instance/iris.json \
		--solver=dca2 2>&1 | tee ../data/log/iris/iris_dca2_seed0.log

# =============================================================================================================================================

solve-iris-adca1:
	mkdir -p ../data/log/iris/
	python3 main.py \
		--instance_file=../data/instance/iris.json \
		--solver=adca1 2>&1 | tee ../data/log/iris/iris_adca1_seed0.log

# =============================================================================================================================================

solve-iris-adca2:
	mkdir -p ../data/log/iris/
	python3 main.py \
		--instance_file=../data/instance/iris.json \
		--solver=adca2 2>&1 | tee ../data/log/iris/iris_adca2_seed0.log

# =============================================================================================================================================

plot-iris-convergence:
	python3 -m scenario.plot.plot_result

# =============================================================================================================================================

plot-iris-clusters:
	python3 -m scenario.plot.plot_result \
		--plot_type=clusters

# =============================================================================================================================================

run-iris: prepare-iris solve-iris-kmeans solve-iris-dca1 solve-iris-dca2 solve-iris-adca1 solve-iris-adca2 plot-iris-convergence plot-iris-clusters

# =============================================================================================================================================

prepare-vote:
	python3 -m sample.prepare_data \
		--dataset=vote

# =============================================================================================================================================

solve-vote-kmeans:
	mkdir -p ../data/log/vote/
	python3 main.py \
		--instance_file=../data/instance/vote.json 2>&1 | tee ../data/log/vote/vote_kmeans_seed0.log

# =============================================================================================================================================

solve-vote-dca1:
	mkdir -p ../data/log/vote/
	python3 main.py \
		--instance_file=../data/instance/vote.json \
		--solver=dca1 2>&1 | tee ../data/log/vote/vote_dca1_seed0.log

# =============================================================================================================================================

solve-vote-dca2:
	mkdir -p ../data/log/vote/
	python3 main.py \
		--instance_file=../data/instance/vote.json \
		--solver=dca2 2>&1 | tee ../data/log/vote/vote_dca2_seed0.log

# =============================================================================================================================================

solve-vote-adca1:
	mkdir -p ../data/log/vote/
	python3 main.py \
		--instance_file=../data/instance/vote.json \
		--solver=adca1 2>&1 | tee ../data/log/vote/vote_adca1_seed0.log

# =============================================================================================================================================

solve-vote-adca2:
	mkdir -p ../data/log/vote/
	python3 main.py \
		--instance_file=../data/instance/vote.json \
		--solver=adca2 2>&1 | tee ../data/log/vote/vote_adca2_seed0.log

# =============================================================================================================================================

plot-vote-convergence:
	python3 -m scenario.plot.plot_result \
		--instance_file=../data/instance/vote.json

# =============================================================================================================================================

plot-vote-clusters:
	python3 -m scenario.plot.plot_result \
		--instance_file=../data/instance/vote.json \
		--plot_type=clusters

# =============================================================================================================================================

run-vote: prepare-vote solve-vote-kmeans solve-vote-dca1 solve-vote-dca2 solve-vote-adca1 solve-vote-adca2 plot-vote-convergence plot-vote-clusters

# =============================================================================================================================================

prepare-adn:
	python3 -m sample.prepare_data \
		--dataset=adn

# =============================================================================================================================================

solve-adn-kmeans:
	mkdir -p ../data/log/adn/
	python3 main.py \
		--instance_file=../data/instance/adn.json 2>&1 | tee ../data/log/adn/adn_kmeans_seed0.log

# =============================================================================================================================================

solve-adn-dca1:
	mkdir -p ../data/log/adn/
	python3 main.py \
		--instance_file=../data/instance/adn.json \
		--solver=dca1 2>&1 | tee ../data/log/adn/adn_dca1_seed0.log

# =============================================================================================================================================

solve-adn-dca2:
	mkdir -p ../data/log/adn/
	python3 main.py \
		--instance_file=../data/instance/adn.json \
		--solver=dca2 2>&1 | tee ../data/log/adn/adn_dca2_seed0.log

# =============================================================================================================================================

solve-adn-adca1:
	mkdir -p ../data/log/adn/
	python3 main.py \
		--instance_file=../data/instance/adn.json \
		--solver=adca1 2>&1 | tee ../data/log/adn/adn_adca1_seed0.log

# =============================================================================================================================================

solve-adn-adca2:
	mkdir -p ../data/log/adn/
	python3 main.py \
		--instance_file=../data/instance/adn.json \
		--solver=adca2 2>&1 | tee ../data/log/adn/adn_adca2_seed0.log

# =============================================================================================================================================

plot-adn-convergence:
	python3 -m scenario.plot.plot_result \
		--instance_file=../data/instance/adn.json

# =============================================================================================================================================

plot-adn-clusters:
	python3 -m scenario.plot.plot_result \
		--instance_file=../data/instance/adn.json \
		--plot_type=clusters

# =============================================================================================================================================

run-adn: prepare-adn solve-adn-kmeans solve-adn-dca1 solve-adn-dca2 solve-adn-adca1 solve-adn-adca2 plot-adn-convergence plot-adn-clusters

# =============================================================================================================================================

compare:
	mkdir -p ../data/comparison
	python3 -m scenario.compare.compare_solutions

# =============================================================================================================================================

plot-table:
	python3 -m scenario.plot.plot_table_comparison

# =============================================================================================================================================

run-all: run-iris run-vote run-adn compare plot-table
