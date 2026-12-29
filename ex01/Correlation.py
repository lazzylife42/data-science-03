from utils.utils import ROOT, correlation_factor, load_dataset


def main():
	df_train = load_dataset(ROOT / "Train_knight.csv")
	y_val = (df_train["knight"] == "Jedi").astype(int)

	results = {"knight": 1.0}
	for col in df_train.columns:
		if col == "knight":
			continue
		results[col] = correlation_factor(df_train[col], y_val)

	for col, r in sorted(results.items(), key=lambda item: item[1], reverse=True):
		print(f"{col:<15}: {r:.6f}")


if __name__ == "__main__":
	main()
