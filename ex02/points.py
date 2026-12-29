import matplotlib.pyplot as plt
import seaborn as sns

from utils.utils import ROOT, load_or_exit, show_or_save


def main():
	df_train = load_or_exit(ROOT / "Train_knight.csv")
	df_test = load_or_exit(ROOT / "Test_knight.csv")

	feat_separate = ("Empowered", "Prescience")
	feat_mix = ("Deflection", "Survival")

	fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(10, 12))

	sns.scatterplot(
		data=df_train,
		x=feat_separate[0],
		y=feat_separate[1],
		hue="knight",
		palette={"Sith": "red", "Jedi": "blue"},
		ax=axes[0][0],
	)
	sns.scatterplot(
		data=df_train,
		x=feat_mix[0],
		y=feat_mix[1],
		hue="knight",
		palette={"Sith": "red", "Jedi": "blue"},
		ax=axes[0][1],
	)
	sns.scatterplot(
		data=df_test,
		x=feat_separate[0],
		y=feat_separate[1],
		color="green",
		label="Knight",
		ax=axes[1][0],
	)
	sns.scatterplot(
		data=df_test,
		x=feat_mix[0],
		y=feat_mix[1],
		color="green",
		label="Knight",
		ax=axes[1][1],
	)

	plt.tight_layout()
	show_or_save(fig, "points.svg")


if __name__ == "__main__":
	main()
