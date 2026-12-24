.PHONY: test syntax demo evidence cuda-test verify

test:
	python3 -m unittest discover -s tests -v

syntax:
	bash -n scripts/check_cuda_env.sh scripts/run_llama_bench.sh scripts/run_env_sweep.sh cuda-lab/run_h20_experiments.sh cuda-lab/profile_runtime_nsys.sh
	python3 -m py_compile reference/widely_linear.py scripts/summarize_bench.py scripts/paired_env_sweep.py scripts/evidence_report.py

demo:
	python3 reference/widely_linear.py

evidence:
	python3 scripts/evidence_report.py --results cuda-lab/results

cuda-test:
	$(MAKE) -C cuda-lab cpu-test

verify: test syntax demo evidence cuda-test
