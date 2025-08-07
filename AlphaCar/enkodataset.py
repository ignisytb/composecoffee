import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader, random_split, ConcatDataset
from torch.nn.utils.rnn import pad_sequence
from datasets import Dataset as hugdataset

from params import *

def collate_batch(batch):
    x_list, y_list = zip(*batch)  # 각각 list of Tensors

    x_batch = pad_sequence(x_list, batch_first=True, padding_value=tokenizer.pad_token_id)  # (B, max_len)
    y_batch = pad_sequence(y_list, batch_first=True, padding_value=tokenizer.pad_token_id)

    return x_batch, y_batch

class Aihub_enko(Dataset):
    def __init__(
            self,
            path,
            tokenizer=None,
            max_length=100,
        ):
        super().__init__()
        
        self.tokenizer = tokenizer
        self.max_length=max_length

        data = hugdataset.load_from_disk("./data/"+path)
        self.x, self.y = [], []
        
        for index in tqdm.tqdm(range(len(data))):
            x = data[index]["원문"]
            y = data[index]["번역문"]

            if self.tokenizer!=None:
                x = self.tokenizer(
                    x, max_length=self.max_length, return_tensors="pt", truncation=True
                )["input_ids"].squeeze(0)
                x = torch.cat([
                    torch.tensor([tokenizer.bos_token_id]),
                    x,
                ])
                y = self.tokenizer(
                    y, max_length=self.max_length, return_tensors="pt", truncation=True
                )["input_ids"].squeeze(0)
                y = torch.cat([
                    torch.tensor([tokenizer.bos_token_id]),
                    y,
                ])
            
            self.x.append(x)
            self.y.append(y)
    
    def __len__(self):
        return len(self.x)
    
    def __getitem__(self, index):
        return self.x[index], self.y[index]
    
datasets = []
for i in range(0, 10):
    datasets.append(Aihub_enko(path=f"aihub-en-ko-translation/{i+1}", tokenizer=tokenizer))

dataset = ConcatDataset(datasets)

dataset_size = int(len(dataset) * 0.01)
train_size = int(dataset_size * 0.8)
validation_size = int(dataset_size * 0.1)
test_size = dataset_size - train_size - validation_size
print(f"Total dataset Size: {dataset_size} | Train dataset size: {train_size} | Validation dataset size: {validation_size} | Test dataset size: {test_size}")

train_dataset, validation_dataset, test_dataset, _ = random_split(dataset, [train_size, validation_size, test_size, len(dataset)-dataset_size])

train_data = DataLoader(train_dataset, batch_size=batchsize, shuffle=True, collate_fn=collate_batch)
validation_data = DataLoader(validation_dataset, batch_size=batchsize, shuffle=True, collate_fn=collate_batch)
test_data = DataLoader(test_dataset, batch_size=batchsize, shuffle=True, collate_fn=collate_batch)

if __name__=="__main__":
    for x, y in train_data:
        print(x.size())
        print(y.size())
        break