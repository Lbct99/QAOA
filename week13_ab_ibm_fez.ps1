python week11_backend_benchmark.py --data hw6_pipeline.npz --backends ibm_fez --layout ibm_fez=2,3,4,5,16,23 --note "ab:pinned" --submit
python week11_backend_benchmark.py --data hw6_pipeline.npz --backends ibm_fez --layout ibm_fez=24,25,37,44,45,46 --note "ab:measured" --submit
python week11_backend_benchmark.py --data hw6_pipeline.npz --backends ibm_fez --layout ibm_fez=6,7,8,9,10,17 --note "ab:reported" --submit
python week11_backend_benchmark.py --data hw6_pipeline.npz --backends ibm_fez --layout ibm_fez=16,22,23,24,25,26 --note "ab:control" --submit
