# download the dataset
from datasets import load_dataset
dataset = load_dataset("stanfordnlp/sst2", cache_dir="./data")

# download the tokenizer and model
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", cache_dir="./models")

#查看数据集的结构
print(dataset)
#查看训练集的第一条数据
print(dataset['train'][0])

#对训练集进行分词和编码
def preprocess_function(examples):
    return tokenizer(examples['sentence'], truncation=True, padding='max_length', max_length=128)
encoded_dataset = dataset.map(preprocess_function, batched=True)
#查看编码后的训练集的第一条数据
print(encoded_dataset['train'][0])


#设置数据集的格式为PyTorch张量，并指定输入和标签的列
encoded_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

#加载预训练的BERT模型，并指定分类任务的标签数量
model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2, cache_dir="./models")

#配置trainer的训练参数
from transformers import TrainingArguments, Trainer
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=1,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_dir="./logs",
    logging_steps=100,
)

#定义评估指标
import numpy as np
import evaluate
metric = evaluate.load("accuracy")
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)

#创建Trainer对象，并传入模型、训练参数、训练集和评估集
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_dataset["train"],
    eval_dataset=encoded_dataset["validation"],
    compute_metrics=compute_metrics
)

trainer.train()