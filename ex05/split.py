import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

from utils.utils import ROOT, load_dataset, show_or_save


def main():
	df_train = load_dataset(ROOT / "Train_knight.csv")

	training, validation = train_test_split(
		df_train, test_size=0.2, stratify=df_train["knight"], random_state=42
	)

	training.to_csv(ROOT / "Training_knight.csv", index=False)
	validation.to_csv(ROOT / "Validation_knight.csv", index=False)

	print(
		f"Training: {len(training)} lignes ({len(training) / len(df_train) * 100:.0f}%)"
	)
	print(
		f"Validation: {len(validation)} lignes ({len(validation) / len(df_train) * 100:.0f}%)"
	)

	fig, ax = plt.subplots(figsize=(8, 5))

	proportions = pd.DataFrame(
		{
			"Train (avant)": df_train["knight"].value_counts(normalize=True),
			"Training": training["knight"].value_counts(normalize=True),
			"Validation": validation["knight"].value_counts(normalize=True),
		}
	)

	proportions.T.plot(kind="bar", ax=ax, color=["red", "blue"])

	ax.set_ylabel("Proportion")
	ax.set_title("Répartition Sith/Jedi avant/après split")
	plt.xticks(rotation=45, ha="right")
	plt.tight_layout()
	show_or_save(fig, "split.svg")


if __name__ == "__main__":
	main()
