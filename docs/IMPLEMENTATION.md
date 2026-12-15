# PathSnap implementation guide

PathSnap matches a sequence of GPS readings to a route through a road network. A trained model scores the candidate road segments for each reading. A sequence decoder then chooses segments that form a more coherent route. The browser displays the result returned by the FastAPI server.

## File structure

```text
PathSnap-PT045/
├── run_all.py
├── Dockerfile, docker-compose.yml
├── README.md, Project_Documentation.md, Technical_Report_PT045.md
├── TWO_LAPTOP_DEMO_GUIDE.md
├── backend/
│   ├── app.py
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── app.js
│   └── style.css
├── src/
│   ├── __init__.py
│   ├── data_processing.py
│   ├── eda.py
│   ├── features.py
│   ├── feature_engineering.py
│   ├── train_models.py
│   ├── bayesian_opt.py
│   ├── hmm_viterbi.py
│   ├── map_viz.py
│   └── generate_static_maps.py
├── models/
│   ├── bayes_optimization.py
│   ├── best_hyperparameters.json
│   └── *.joblib
├── plots/*.png
├── results/*.csv
├── folium_maps/*.html
├── team/
└── docs/IMPLEMENTATION.md
```

## Follow a trip from the browser to a route

1. Open the dashboard served under `/ui` or point the dashboard on a second machine at the API server. [`frontend/index.html`](../frontend/index.html) defines the dashboard, [`frontend/style.css`](../frontend/style.css) supplies the layout, and [`frontend/app.js`](../frontend/app.js) checks the endpoint, loads trips and benchmark data, submits the selected trip, and displays matching results.
2. [`backend/app.py`](../backend/app.py) loads the tuned model at server startup. `GET /api/trips` reads available evaluation trips. `POST /api/match` accepts a trip ID and derives road candidates for that trip. `GET /api/models` reads saved benchmark tables, and `GET /api/map/{trip_id}` serves an HTML map.
3. [`src/data_processing.py`](../src/data_processing.py) loads the trip and road data, converts longitude and latitude to local metric coordinates, and builds the spatial network. [`src/features.py`](../src/features.py) uses the spatial index to find candidate arcs and builds the feature rows passed to the classifier.
4. The classifier supplies per-candidate probabilities. [`src/hmm_viterbi.py`](../src/hmm_viterbi.py) decodes a complete sequence using those scores and transition information from the road network. This lets the route calculation account for how consecutive segments connect.
5. [`src/map_viz.py`](../src/map_viz.py) creates Folium maps combining the GPS trace, road network, and matching results. The API returns the result and a map URL for the dashboard.

## Training and experiment files

| File | Role |
| --- | --- |
| [`run_all.py`](../run_all.py) | Runs exploratory analysis, feature extraction, training, tuning, route evaluation, and map generation in order with `--pipeline`. With `--server`, starts Uvicorn. The default checks model and result artifacts first. |
| [`src/eda.py`](../src/eda.py) | Summarizes dataset scale, GPS samples, and network statistics and writes plots and tables. |
| [`src/features.py`](../src/features.py) | Defines the feature order shared by training and inference and can write a combined candidate table. |
| [`src/train_models.py`](../src/train_models.py) | Trains and compares the classifiers and measures performance at the candidate and observation levels. |
| [`src/bayesian_opt.py`](../src/bayesian_opt.py) | Tunes the model with Optuna and saves tuning results and the selected artifact. |
| [`src/hmm_viterbi.py`](../src/hmm_viterbi.py) | Also contains the script that compares route decoding with classifier-only matching. |
| [`src/generate_static_maps.py`](../src/generate_static_maps.py) | Generates a static geographic plot for inspection or reporting. |
| [`src/__init__.py`](../src/__init__.py) | Package marker. |
| [`src/feature_engineering.py`](../src/feature_engineering.py) and [`models/bayes_optimization.py`](../models/bayes_optimization.py) | Short verification placeholders. The active implementations are in `src/features.py` and `src/bayesian_opt.py`. |
| [`backend/requirements.txt`](../backend/requirements.txt) | Lists the API, numerical, model, mapping, and plotting dependencies. |
| [`Dockerfile`](../Dockerfile) and [`docker-compose.yml`](../docker-compose.yml) | Package the API and UI, expose port 8000, and define the local service and checkout mount. |

The [model directory](../models/) contains serialized estimators and tuning parameters. [Results](../results/) contains benchmark tables and generated features. [Plots](../plots/) and [Folium maps](../folium_maps/) are rendered outputs. The [team folder](../team/) holds repository contribution scripts and their usage notes.

Check the [README](../README.md) and [two-machine setup](../TWO_LAPTOP_DEMO_GUIDE.md) for runtime prerequisites, including the expected evaluation dataset directories. The [technical report](../Technical_Report_PT045.md) and [design document](../Project_Documentation.md) explain the model comparison, projection, feature math, and decoder choices in more detail.
