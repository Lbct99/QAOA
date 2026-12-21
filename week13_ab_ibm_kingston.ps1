python week11_backend_benchmark.py --data hw6_pipeline.npz --backends ibm_kingston --layout ibm_kingston=67,68,69,70,71,78 --note "ab:pinned+reported" --submit
python week11_backend_benchmark.py --data hw6_pipeline.npz --backends ibm_kingston --layout ibm_kingston=57,66,67,68,69,70 --note "ab:measured" --submit
python week11_backend_benchmark.py --data hw6_pipeline.npz --backends ibm_kingston --layout ibm_kingston=69,70,71,72,78,89 --note "ab:control" --submit
