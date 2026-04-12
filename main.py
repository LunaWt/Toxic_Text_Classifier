import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score


### DATA PROCESSING
df = pd.read_csv('C:/Users/lunaw/Toxic_Text_Classifier/dataset/train.csv')
text = df['comment_text']
label_columns = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
labels = df[label_columns]
device = 'cuda' if torch.cuda.is_available() else 'cpu'

x_train, x_val, y_train, y_val = train_test_split(
    text, labels,
    test_size=0.2,
    shuffle=True,
    random_state=42,
    stratify=labels['toxic']
)

# print(y_train.to_numpy()[:, 0].sum() / y_val.to_numpy()[:, 0].sum())
# print(y_train.to_numpy()[:, 1].sum() / y_val.to_numpy()[:, 1].sum())
# print(y_train.to_numpy()[:, 2].sum() / y_val.to_numpy()[:, 2].sum())
# print(y_train.to_numpy()[:, 3].sum() / y_val.to_numpy()[:, 3].sum())
# print(y_train.to_numpy()[:, 4].sum() / y_val.to_numpy()[:, 4].sum())
# print(y_train.to_numpy()[:, 5].sum() / y_val.to_numpy()[:, 5].sum())
# exit()

vectorizer = TfidfVectorizer(
    max_features=20000,
    lowercase=True,
    ngram_range=(1, 2)
)
x_train_tfidf = (vectorizer.fit_transform(x_train))
x_val_tfidf = (vectorizer.transform(x_val))
#######################################################################



##DATASET
class ToxicTextDataset(Dataset):
    def __init__(self, feature, labels):
        super().__init__()
        dense = feature.toarray().astype(np.float32)
        self.feature = torch.from_numpy(dense)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    
    def __len__(self):
        return self.feature.shape[0]

    
    def __getitem__(self, idx):
        return self.feature[idx], self.labels[idx]


train_dataset = ToxicTextDataset(x_train_tfidf, y_train.values)
val_dataset = ToxicTextDataset(x_val_tfidf, y_val.values)
batch_size = 4000

train_loader = DataLoader(train_dataset, batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size, shuffle=False, num_workers=0)
#######################################################################################



##MODEL CLASS
class ToxicClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.layer2 = nn.Linear(hidden_size, output_size)


    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.layer2(x)

        return x
################################################################



## MODEL CREATION
model = ToxicClassifier(20000, 256, 6).to(device)
optimizer = optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.05)
criterion = torch.nn.BCEWithLogitsLoss()
epochs = 80
best_f1_score_macro = -1000
epochs_without_improving = 0
###################################################################

##TRAINING LOOP
for epoch in range(epochs):
    batch_labels_all = []
    preds_all = []
    ##TRAIN
    model.train()
    train_loss = 0
    
    for batch_data, batch_labels in train_loader:
        batch_data = batch_data.to(device)
        batch_labels = batch_labels.to(device)

        optimizer.zero_grad()
        logits = model(batch_data)
        loss = criterion(logits, batch_labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
############################################################################################################
    
    ## EVAL
    model.eval()
    val_loss = 0

    with torch.no_grad():
        for batch_data, batch_labels in val_loader:
            batch_data = batch_data.to(device)
            batch_labels = batch_labels.to(device)

            logits = model(batch_data)
            loss = criterion(logits, batch_labels)

            val_loss += loss.item()
            probs = torch.sigmoid(logits)
            preds = torch.round(probs)
            preds_all.append(preds.cpu())
            batch_labels_all.append(batch_labels.cpu())
    
    ##LOSS
    train_loss_avg = train_loss / len(train_loader)
    val_loss_avg = val_loss / len(val_loader)
    
    ##F1 SCORE
    preds_all = (torch.cat(preds_all, dim=0)).numpy()
    batch_labels_all = (torch.cat(batch_labels_all, dim=0)).numpy()
    f1_score_micro = f1_score(y_true=batch_labels_all, y_pred=preds_all, average='micro', zero_division=0)
    f1_score_macro = f1_score(y_true=batch_labels_all, y_pred=preds_all, average='macro', zero_division=0)
    
    
    if f1_score_macro > best_f1_score_macro:
        best_f1_score_macro = f1_score_macro
        epochs_without_improving = 0
        torch.save({
            "model_state_dict": model.state_dict(),
            "input_size": 20000,
            "hidden_size": 256,
            "output_size": 6,
            "label_columns": label_columns,
            "threshold": 0.5,
        }, "best_toxic_model.pt")
    else:
        epochs_without_improving += 1
######################################################################################
    
    ##PRINT
    

    
    if epoch % 5 == 0:
        print(f'Epoch {epoch:3d}/{epochs} | '
            f'Train loss: {train_loss_avg:.4f} | '
            f'Val loss: {val_loss_avg:.4f}')
        print(f"\nMicro f1 score: {f1_score_micro}")
        print(f"Macro f1 score: {f1_score_macro}")
            
    
    
    if epochs_without_improving >= 5:
        print(f'Early stopping at epoch: {epoch} with loss {val_loss_avg}')
        break
##################################################################################

joblib.dump(vectorizer, "tfidf_vectorizer.joblib")
