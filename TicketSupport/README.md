# Customer support ticket router

[ticketSupport.ipynb](ticketSupport.ipynb) predicts the intent of a customer message and returns a department, priority, sentiment label, and suggested action. It trains on 26,872 synthetic support messages across 27 intents. The classifier uses the message text from `instruction` to predict the `intent` label. [Bitext customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)

## Run the notebook

From the repository root, install the dependencies in your Python environment and launch Jupyter.

```bash
python -m pip install jupyterlab datasets numpy pandas matplotlib seaborn scikit-learn
python -m jupyterlab TicketSupport/ticketSupport.ipynb
```

Run sections 1–3 and 5–6 for the routing workflow. The first run downloads the Bitext dataset from Hugging Face. To also run the DistilBERT comparison in section 4, install the additional dependencies in the same environment.

```bash
python -m pip install "transformers>=4.48,<5" torch accelerate
```

The optional comparison also downloads the pretrained DistilBERT checkpoint. Fine-tuning runs for two epochs and benefits from a GPU.

## Try a ticket

After running section 5, enter a message in a new notebook cell.

```python
route_ticket("My card was charged twice. Please fix this immediately.")
```

In the saved run, this example produces the `payment_issue` intent, routes the ticket to Finance with High priority and Negative sentiment, and suggests investigating the payment or billing record.

## Method and results

The notebook compares TF-IDF pipelines with Naive Bayes, logistic regression, Linear SVM, and random forest on a stratified 80/20 split. It selects the Linear SVM by macro F1. In the saved run, it achieved about 99.5% accuracy and 0.995 macro F1 on 5,375 test messages.

DistilBERT achieved about 98.6% accuracy and 0.986 macro F1 using a separate split of a sample capped at 300 messages per intent. The different splits limit direct comparison. Synthetic phrasing can inflate random-split scores, and the rule-based department, priority, sentiment, and suggested-action outputs lack independent evaluation.
