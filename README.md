**GPU-Power Forecasting with Liquid Neural Networks**
High-density AI clusters now dominate hyperscale data centers, driving multi-megawatt, second-to-second swings in electrical demand. Traditional forecasting methods—statistical ARIMA models, deep LSTMs, or simple rule-based alarms—struggle to anticipate the sharp power ramps produced by large-language-model (LLM) checkpoints, inference bursts, and dynamic workload scheduling. Leveraging bio-inspired Liquid Neural Networks (Closed-form Continuous-time and Liquid Time-Constant cells), our open-source toolkit learns the underlying continuous-time dynamics with just a handful of neurons, delivering precise forecast and >99 % directional accuracy. The framework slots directly into grid-aware orchestration, demand-flexibility markets, and battery-energy-storage dispatch, helping operators maintain stability in low-inertia, converter-dominated power systems.

## Quick-Start  ⏱️
```bash
git clone https://github.com/<user>/<repo>.git
cd <repo>
pip install -r requirements.txt            # installs ncps, TF, scikit-learn …
python cfc_forecaster.py                   # trains & writes artefacts to ./output

**## Acknowledgements**

This project builds upon the **Liquid Neural Network** implementation provided by
[mlech26l/ncps](https://github.com/mlech26l/ncps) – a TensorFlow & PyTorch
re-implementation of  
*Liquid Time-Constant Networks* (Hasani et al., 2020) and  
*Closed-form Continuous-time Networks* (Hasani et al., 2022).

The original code is distributed under the Apache-2.0 licence; see `/LICENSE`
and `/NOTICE` for details.
