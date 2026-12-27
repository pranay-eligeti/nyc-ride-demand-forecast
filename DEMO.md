# 30-second demo

Say first: "These are recorded yellow-taxi pickups, a proxy for ride activity, not Uber demand."

```bash
pip install -r requirements.txt        # once, before the demo
streamlit run app.py
```

1. (10 s) Pick a zone such as Midtown Center. Actual pickups against the 1 h model and "same hour
   last week"; the error table underneath updates with the window.
2. (10 s) On the map, switch from observed pickups to model WAPE: errors concentrate in zones with
   very few trips.
3. (10 s) Show the full-test table: 1 h MAE 9.09 for boosting against 12.89 for the best baseline.

Backup without a browser:

```bash
python demo.py --sample                # synthetic, standard library only
python -m unittest test_pipeline -v    # leakage and pipeline tests, offline
```
