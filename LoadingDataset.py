from datasets import load_dataset
import random
import csv

# Load the dataset
dataset = load_dataset("scb10x/thai-dialect-isan-dataset")

for i in range(3):
  print(dataset["train"][i]["thai_spelling"])
  print()

n = len(dataset['train'])
a = random.sample(range(0, n), k=100)
fields = ["isan_spelling", "thai_spelling"]
filename = "isan.csv"
# with open(filename, "w", newline="", encoding="utf-8") as csvfile:
#   csvwriter = csv.writer(csvfile)
#   csvwriter.writerow(fields)
#   for i in a:
#     csvwriter.writerow([
#       dataset["train"][i]["isan_spelling"], 
#       dataset["train"][i]['thai_spelling']
#     ])