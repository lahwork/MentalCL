from .data_utils import read_json
import torch
import wandb
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn import metrics


class QwenDataset(Dataset):
    def __init__(self, text, targets, tokenizer, max_len):
        self.max_len = max_len
        self.text = text
        self.tokenizer = tokenizer
        self.targets = targets

    def __len__(self):
        return len(self.text)

    def __getitem__(self, index):
        text = str(self.text[index]) # Ensure text is string
        input_ids = self.tokenizer.encode_plus(
            text,
            truncation=True,
            max_length=self.max_len,
            padding='max_length',
            return_tensors="pt"
        )

        return {
            'ids': input_ids.input_ids[0],
            'attention_mask': input_ids.attention_mask[0],
            'targets': torch.tensor(self.targets[index], dtype=torch.long) # Use torch.long for CrossEntropyLoss
        }


def build_dataloader(data_x, data_y, max_len, batch_size, tokenizer):
    dataset = QwenDataset(data_x, data_y, tokenizer, max_len)
    return DataLoader(dataset, batch_size=batch_size, num_workers=0, shuffle=True, pin_memory=True)


def evaluate(model, data_loader, loss_fn, device):
    model.eval()
    val_loss = 0.
    fin_targets = []
    fin_outputs = []
    with torch.no_grad():
        for _, data in enumerate(data_loader):
            ids = data['ids'].to(device)
            targets = data['targets'].to(device)
            outputs = model(ids)
            loss = loss_fn(outputs, targets)
            val_loss += loss.item()

            outputs_softmax = torch.softmax(outputs, dim=-1)
            fin_outputs.extend(torch.argmax(outputs_softmax, dim=-1).cpu().detach().numpy().tolist())
            fin_targets.extend(targets.cpu().detach().numpy().tolist())

    val_loss /= len(data_loader)
    weighted_f1 = f1_score(fin_targets, fin_outputs, average='weighted', zero_division=0)
    
    return val_loss, weighted_f1, fin_targets, fin_outputs


def test(model, test_iter, loss_fn, device):
    """
    Evaluates the model on the test set.
    MODIFIED: Returns both predictions and true labels.
    """
    model.eval()
    test_loss, test_f1, fin_targets, fin_outputs = evaluate(model, test_iter, loss_fn, device)
    msg = 'Test Loss: {0:>5.2},  Test F1: {1:>6.2%}'
    print(msg.format(test_loss, test_f1))
    print("--- Test Set Classification Report ---")
    report = metrics.classification_report(fin_targets, fin_outputs, digits=4, zero_division=0)
    print(report)
    return fin_outputs, fin_targets # Return both for final analysis


def train_val_epoch(epochs, model, train_loader, val_loader, test_loader, optimizer,
                    loss_fn, n_steps_per_epoch, device, lr_scheduler, history_list=None):
    """
    Main training and validation loop.
    MODIFIED: 
    1. Accepts a `history_list` to store metrics for local plotting.
    2. Returns final predictions and true labels from the test set.
    """
    total_batch = 0
    last_improve = 0
    dev_best_loss = float('inf')
    require_improvement = 1000 # Stop if no improvement after this many batches

    for epoch in range(epochs):
        print(f"--- Epoch {epoch + 1}/{epochs} ---")
        model.train()
        for step, data in enumerate(train_loader):
            ids = data['ids'].to(device)
            targets = data['targets'].to(device)
            
            outputs = model(ids)
            loss = loss_fn(outputs, targets)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_batch += 1

            if total_batch % 50 == 0:
                model.eval() # Switch to eval mode for metrics
                true = targets.data.cpu()
                predic = torch.max(outputs.data, 1)[1].cpu()
                train_f1 = metrics.f1_score(true, predic, average='weighted', zero_division=0)
                
                val_loss, val_f1, _, _ = evaluate(model, val_loader, loss_fn, device)
                test_loss, test_f1, _, _ = evaluate(model, test_loader, loss_fn, device)
                
                model.train() # Switch back to train mode

                if val_loss < dev_best_loss:
                    dev_best_loss = val_loss
                    improve = '*'
                    last_improve = total_batch
                else:
                    improve = ''

                msg = ('Iter: {0:>6},  Train Loss: {1:>5.3},  Train F1: {2:>6.2%},  '
                       'Val Loss: {3:>5.3},  Val F1: {4:>6.2%},  Test F1: {5:>6.2%},  LR: {6:.2e} {7}')
                print(msg.format(total_batch, loss.item(), train_f1, val_loss, val_f1, test_f1, optimizer.param_groups[0]['lr'], improve))

                metrics_wb = {
                    "train/Train_Loss": loss.item(),
                    "train/Train_f1": train_f1,
                    "train/learning_rate": optimizer.param_groups[0]['lr'],
                    "val/Val_Loss": val_loss,
                    "val/Val_f1": val_f1,
                    "test/test_Loss": test_loss,
                    "test/test_f1": test_f1,
                }
                wandb.log(metrics_wb)
                if history_list is not None:
                    history_list.append(metrics_wb)

                lr_scheduler.step(val_loss)

            if total_batch - last_improve > require_improvement:
                print("No optimization for a long time, auto-stopping...")
                # Run final test and return results
                final_predictions, final_targets = test(model, test_loader, loss_fn, device)
                return final_predictions, final_targets

    # Final test after all epochs are complete
    print("--- Training complete. Running final test. ---")
    final_predictions, final_targets = test(model, test_loader, loss_fn, device)
    return final_predictions, final_targets

