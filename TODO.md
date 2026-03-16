# EcoX-Edge Implementation TODO
Current Working Directory: c:/Users/ML/Downloads/old research paper/ecox_edge_code

## Plan Breakdown (Approved: Create modular .py from thesis notebooks + paper specs)

# 1. Data & Preprocessing [Priority 1 - Foundation] ✅
- [x] `data/milling_dataset.py` - Load mill.mat (6 sensors), RUL linear, config splits, Dataset
- [x] `data/cmapss_dataset.py` - CMAPSS FD001, piecewise RUL, 14 sensors, Dataset
</xai:function_call name="ask_followup_question">
<parameter name="question">cmapss_dataset.py created (TODO updated). CMAPSS files at datasets/CMAPSSData.zip? Unzip if needed? Next: Priority 2 Models - Create conv_vae.py (Table 5 exact), cnn_transformer.py (Table 6), ppo_agent.py? Confirm datasets/mill dataset/mill.mat exists for testing.
- [x] `src/preprocessing/preprocessor.py` - Windowing + Butterworth N=4 adaptive PSD cutoffs (Table 3)

### 2. Models [Priority 2] ✅
- [x] `src/models/conv_vae.py` - Conv-VAE Table 5 (latent=32, [64,128,256] stride2, β-warmup)
- [x] `src/models/cnn_transformer.py` - Hybrid CNN-Transformer Table 6 (128 filters, 4heads d_k=32)
- [x] `src/models/ppo_agent.py` - Gym env offline MDP, PPO Table 7 (state=[ŷ,HI,Ê], α=0.7 λ=0.3)

### 3. Training [Priority 3] ✅
- [x] `src/training/train_vae.py` - Sequential, β warmup 25/50 epochs
- [x] `src/training/train_predictor.py` - On VAE augmented data
- [x] `src/training/train_ppo.py` - Use predictor for MDP

### 4. Utils & Pipeline [Priority 4] ✅
- [x] `src/utils/metrics.py` - rmse/r2/cmapss_score
- [x] `src/utils/visualizer.py` - RUL/SHAP/policy plots (match fig3-7)
- [x] `src/explainability/shap_explainer.py` - KernelSHAP bg=100 test=500
- [x] `src/compression/compressor.py` - Prune 30%/60% + INT8, size/latency
- [x] `run_pipeline.py` - Sequential Alg 3: preprocess→vae→aug→predictor→ppo→shap→compress

### 5. Testing/Deploy [Priority 5]
- [ ] Install reqs `pip install -r requirements.txt`
- [ ] Run milling `python run_pipeline.py --config configs/milling.yaml`
- [ ] Verify R²=0.985 RMSE=0.054, figs match paper
- [ ] Edge test (user provide Jetson/RPi)

Progress tracked here. Step-by-step confirmation after each file.

