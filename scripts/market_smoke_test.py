from atr_quant_ml import __version__
from atr_quant_ml.data import download_ohlcv
from atr_quant_ml.data.targets import build_targets
from atr_quant_ml.features import build_features


print("=" * 65)
print("ALGOTRADINGRESEARCH - ATR QUANT ML")
print(f"Market Data & Feature Engine v{__version__}")
print("=" * 65)

symbol = "^GSPC"

df = download_ohlcv(
    symbol,
    start="1980-01-01",
)

features = build_features(df)
targets = build_targets(df, horizon=21)

dataset = features.join(targets).dropna()

print("Symbol              :", symbol)
print("Market observations :", len(df))
print("Start date          :", df.index.min())
print("End date            :", df.index.max())
print("Feature count       :", features.shape[1])
print("Feature rows        :", len(features))
print("Labeled observations:", len(dataset))
print("Up frequency        :", round(dataset["target"].mean(), 4))

print("\nLatest features:")
print(features.iloc[-3:, :6].to_string())

assert features.shape[1] == 69
assert not dataset.empty

print("=" * 65)
print("STATUS: MARKET ENGINE PASSED")
print("=" * 65)
