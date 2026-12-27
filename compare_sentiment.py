
import time
from data.sentiment_models import FinancialSentimentModel

headlines = [
    "HDFC Bank reports record profits and strong revenue growth.",
    "HDFC Bank suffers massive losses amid rising bad loans.",
    "HDFC Bank announces its annual general meeting.",
    "The bank's net profit increases significantly.",
    "The company faces serious fraud allegations and regulatory action."
]

finbert = FinancialSentimentModel(prefer_finbert=True)
vader = FinancialSentimentModel(prefer_finbert=False)

def show_result(name, model, headline):
    print(f"\n--- {name} ---")

    start = time.perf_counter()

    try:
        result = model.score(headline)
        elapsed = (time.perf_counter() - start) * 1000

        print("Sentiment       :", result.get("label", "N/A"))
        print("Score           :", result.get("score", "N/A"))
        print("Confidence      :", result.get("confidence", "N/A"))
        print("Backend         :", result.get("backend", "N/A"))
        print("Inference time  :", f"{elapsed:.2f} ms")

        # Display model-specific score details if available
        if name == "VADER":
            print("Compound score  :", result.get("score", "N/A"))

        # Display probabilities if the model exposes them
        probabilities = result.get("probabilities")
        if probabilities:
            print("Class probabilities:")
            for label, value in probabilities.items():
                print(f"  {label:<10}: {value:.4f}")

    except Exception as error:
        print("ERROR:", error)


print("\n" + "=" * 70)
print("       RIO PROJECT - FINBERT vs VADER COMPARISON")
print("=" * 70)

for index, headline in enumerate(headlines, 1):
    print(f"\n\nHEADLINE {index}: {headline}")
    print("-" * 70)

    show_result("FINBERT", finbert, headline)
    show_result("VADER", vader, headline)

    print("\n" + "=" * 70)

print("\nALL SENTIMENT ANALYSES COMPLETED")
