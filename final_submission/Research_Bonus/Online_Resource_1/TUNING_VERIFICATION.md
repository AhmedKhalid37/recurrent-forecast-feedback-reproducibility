# Tuning configuration and run environment

The original factorial seeds were 42, 123, 2026. The additional factorial seeds were 1701, 3255. The original validation selections remain fixed.

All tuning trials used seed 42 and ranked candidates by validation NRMSE under each model's evaluation procedure. For RNN, LSTM, GRU, N-HiTS and PatchTST, each configuration used 3 training epochs, 128 training origins and 12 validation origins with batch size 64. The recurrent trials held span at 50, clipping on at norm 1.0 and feedback observed. Each recurrent architecture tried learning rates 0.0001, 0.0003, 0.001, 0.003, 0.01.

Each ESN tuning trial used a 200-unit reservoir and one ridge readout fit on 6,000 collected states after 100 washout steps, with 12 validation origins and no gradient epochs. Its candidates, given as (spectral radius, leak, ridge), were (0.7, 0.3, 0.0001), (0.9, 0.5, 0.0001), (0.9, 0.8, 0.001), (1.05, 0.3, 0.001), (0.7, 0.8, 0.01).

The N-HiTS candidates, given as (width, dropout, learning rate), were (64, 0.0, 0.001), (64, 0.0, 0.003), (64, 0.0, 0.01), (128, 0.1, 0.001), (128, 0.1, 0.003). The PatchTST candidates, given as (patch length, width, learning rate), were (16, 32, 0.001), (16, 32, 0.003), (16, 32, 0.01), (12, 64, 0.001), (20, 64, 0.001). No tuning candidate used the test period.

Forecast models ran with Python 3.12.10, PyTorch 2.9.1+cu128 and CUDA 12.8 on Windows 11 and an NVIDIA GeForce RTX 5070 Ti.

The locked run configuration is in evidence/original/run/config.json. The saved tuning records are in evidence/original/run/fits/tuning. Each task and model family has five successful seed-42 tuning records. Their saved hyperparameters agree with the frozen configuration and implementation. The archived forecast and inference results are unchanged.
