# Mount Drive
from google.colab import drive

drive.mount('/content/drive')

 #STEP 1: Setup and Imports
# ============================================================================
!pip install transformers datasets accelerate wandb peft bitsandbytes -q

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoConfig,
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup
)
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import warnings
warnings.filterwarnings('ignore')


# Paths
PROJECT_DIR = '/content/drive/MyDrive/amazon_ml_challenge/dataset/cleaned/'
TRAIN_CSV = f'{PROJECT_DIR}/train_split_cleaned_further.csv'
VAL_CSV = f'{PROJECT_DIR}/val_split_cleaned_further.csv'
TEST_CSV = f'{PROJECT_DIR}/test_processed_cleaned_further.csv'


# ============================================================================
# STEP 2: Model Selection Guide
# ============================================================================
print("="*80)
print("AVAILABLE MODELS FOR FINE-TUNING")
print("="*80)
print("""
1. microsoft/deberta-v3-base (184M params) ⭐ RECOMMENDED
   - State-of-the-art performance
   - Better than RoBERTa on most tasks
   - Efficient attention mechanism

2. microsoft/deberta-v3-large (435M params)
   - Even better performance
   - More parameters, slightly slower

3. roberta-large (355M params)
   - Classic choice, proven performance
   - Good for general text understanding

4. google/electra-large-discriminator (335M params)
   - Very efficient training
   - Good at understanding nuances

5. bert-large-uncased (340M params)
   - Baseline model, still competitive|

Choose based on your compute and time constraints!
""")



# ============================================================================
# STEP 3: Configuration
# ============================================================================

# 🎯 SELECT YOUR MODEL HERE
MODEL_NAME = 'google/electra-large-discriminator'  # ⚠️ CHANGE THIS IF NEEDED

# Training configuration
# CONFIG = {
#     'model_name': MODEL_NAME,
#     'max_length': 256,  # Adjust based on your text length
#     'batch_size': 24,   # Reduce if OOM (8 or 4)
#     'gradient_accumulation_steps': 2,  # Effective batch size = 16 * 2 = 32
#     'learning_rate': 2e-5,  # Good starting point for transformers
#     'epochs': 5,
#     'warmup_ratio': 0.1,
#     'weight_decay': 0.01,
#     'max_grad_norm': 1.0,
#     'scheduler': 'cosine',  # 'linear' or 'cosine'
#     'pooling': 'mean',  # 'cls', 'mean', 'max', or 'concat'
#     'freeze_layers': 0,  # Number of layers to freeze (0 = train all)
#     'dropout': 0.1,
#     'use_fp16': True,  # Mixed precision training
#     'text_column': 'catalog_content',  # ⚠️ CHANGE THIS TO YOUR COLUMN
# }

CONFIG = {
    'model_name': MODEL_NAME,
    'max_length': 256,                # Keep as is unless text is very long
    'batch_size': 32,                 # Increase batch size for faster training on A100 (if memory allows)
    'gradient_accumulation_steps': 1, # Reduce accumulation as batch size is increased
    'learning_rate': 3e-5,            # Slightly higher starting LR for faster convergence with cosine schedule
    'epochs': 25,                    # More epochs for better fine-tuning with early stopping
    'warmup_ratio': 0.1,              # Warmup 10% of steps to stabilize initial LR scaling
    'weight_decay': 0.01,             # Standard weight decay to avoid overfitting
    'max_grad_norm': 1.0,             # Gradient clipping for training stability
    'scheduler': 'cosine',            # Cosine schedule with warmup is effective for transformers
    'pooling': 'cls',                 # Change to 'cls' pooling for better regression signal
    'freeze_layers': 4,               # Freeze first 4 layers initially to stabilize fine-tuning
    'dropout': 0.2,                   # Slightly higher dropout to reduce risk of overfitting
    'use_fp16': True,                 # Mixed precision to speed up training on A100
    'text_column': 'catalog_content',
}

print(f"\n✅ Selected Model: {MODEL_NAME}")
print(f"✅ Max Length: {CONFIG['max_length']}")
print(f"✅ Batch Size: {CONFIG['batch_size']} (effective: {CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps']})")
print(f"✅ Pooling Strategy: {CONFIG['pooling']}")


# ============================================================================
# STEP 4: Load Data
# ============================================================================
print("\nLoading data...")
train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)
test_df = pd.read_csv(TEST_CSV)

# Check if text column exists
if CONFIG['text_column'] not in train_df.columns:
    print(f"\n⚠️ ERROR: Column '{CONFIG['text_column']}' not found!")
    print(f"Available columns: {list(train_df.columns)}")
    raise ValueError("Update CONFIG['text_column']")


# ============================================================================
# STEP 6: Dataset Class
# ============================================================================
class PriceDataset(Dataset):
    def __init__(self, texts, targets, tokenizer, max_length):
        self.texts = texts
        self.targets = targets
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        target = self.targets[idx]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'target': torch.tensor(target, dtype=torch.float)
        }



# ============================================================================
# STEP 7: Model Architecture with Multiple Pooling Options
# ============================================================================
class TransformerPricePredictor(nn.Module):
    def __init__(self, model_name, pooling='mean', dropout=0.1, freeze_layers=0):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.transformer = AutoModel.from_pretrained(model_name, config=self.config)
        self.pooling = pooling

        # Freeze layers if specified
        if freeze_layers > 0:
            # Freeze embeddings
            for param in self.transformer.embeddings.parameters():
                param.requires_grad = False

            # Freeze specified number of encoder layers
            if hasattr(self.transformer, 'encoder'):
                for layer in self.transformer.encoder.layer[:freeze_layers]:
                    for param in layer.parameters():
                        param.requires_grad = False

        # Determine hidden size
        hidden_size = self.config.hidden_size
        if pooling == 'concat':
            hidden_size *= 3  # cls + mean + max

        # Regression head
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )

    def pool_features(self, last_hidden_state, attention_mask):
        """Different pooling strategies"""
        if self.pooling == 'cls':
            return last_hidden_state[:, 0]

        elif self.pooling == 'mean':
            # Mean pooling with attention mask
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            return sum_embeddings / sum_mask

        elif self.pooling == 'max':
            # Max pooling
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            last_hidden_state[input_mask_expanded == 0] = -1e9
            return torch.max(last_hidden_state, 1)[0]

        elif self.pooling == 'concat':
            # Concatenate cls, mean, and max pooling
            cls = last_hidden_state[:, 0]

            input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            mean = sum_embeddings / sum_mask

            last_hidden_state_copy = last_hidden_state.clone()
            last_hidden_state_copy[input_mask_expanded == 0] = -1e9
            max_pool = torch.max(last_hidden_state_copy, 1)[0]

            return torch.cat([cls, mean, max_pool], dim=1)

    def forward(self, input_ids, attention_mask):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.pool_features(outputs.last_hidden_state, attention_mask)
        return self.regressor(pooled).squeeze(-1)


# ============================================================================
# STEP 8: Training Function
# ============================================================================
def train_epoch(model, dataloader, optimizer, scheduler, device, scaler, gradient_accumulation_steps):
    model.train()
    total_loss = 0
    pbar = tqdm(dataloader, desc='Training')

    optimizer.zero_grad()

    for i, batch in enumerate(pbar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        targets = batch['target'].to(device)

        # Mixed precision training
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            predictions = model(input_ids, attention_mask)
            loss = nn.MSELoss()(predictions, targets)
            loss = loss / gradient_accumulation_steps

        # Backward pass
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # Update weights
        if (i + 1) % gradient_accumulation_steps == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['max_grad_norm'])
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['max_grad_norm'])
                optimizer.step()

            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * gradient_accumulation_steps
        pbar.set_postfix({'loss': total_loss / (i + 1)})

    return total_loss / len(dataloader)

def validate(model, dataloader, device):
    model.eval()
    predictions = []
    targets = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validating'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            target = batch['target'].to(device)

            pred = model(input_ids, attention_mask)
            predictions.extend(pred.cpu().numpy())
            targets.extend(target.cpu().numpy())

    predictions = np.array(predictions)
    targets = np.array(targets)

    # Calculate SMAPE on the absolute price
    targets_abs = np.expm1(targets)
    predictions_abs = np.expm1(predictions)

    mse = np.mean((predictions - targets) ** 2)
    mae = np.mean(np.abs(predictions - targets))
    smape_score_log = smape_exp(targets, predictions)
    smape_score_abs = smape(targets_abs, predictions_abs)


    return predictions, targets, mse, mae, smape_score_log, smape_score_abs


# ============================================================================
# SMAPE Loss Function
# ============================================================================
class SMAPELoss(nn.Module):
    """
    Symmetric Mean Absolute Percentage Error Loss
    SMAPE = (1/n) * Σ |predicted - actual| / ((|actual| + |predicted|)/2)
    """
    def __init__(self, epsilon=1e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, y_pred, y_true):
        """
        Args:
            y_pred: predicted log prices (tensor)
            y_true: actual log prices (tensor)
        Returns:
            SMAPE loss (scalar tensor)
        """
        # Convert from log space to original price space
        pred_price = torch.exp(y_pred)
        true_price = torch.exp(y_true)

        # Calculate SMAPE
        numerator = torch.abs(pred_price - true_price)
        denominator = (torch.abs(true_price) + torch.abs(pred_price)) / 2.0 + self.epsilon

        smape = torch.mean(numerator / denominator)
        return smape




# ============================================================================
# Updated SMAPE Metric Function
# ============================================================================
def calculate_smape(y_pred, y_true, epsilon=1e-8):
    """
    Calculate SMAPE: (1/n) * Σ |predicted_price - actual_price| / ((|actual_price| + |predicted_price|)/2)

    Args:
        y_pred: predicted log prices (numpy array)
        y_true: actual log prices (numpy array)
    Returns:
        SMAPE score (float)
    """
    # Convert from log space to original price space
    pred_price = np.exp(y_pred)
    true_price = np.exp(y_true)

    # Calculate SMAPE
    numerator = np.abs(pred_price - true_price)
    denominator = (np.abs(true_price) + np.abs(pred_price)) / 2.0 + epsilon

    smape = np.mean(numerator / denominator)
    return smape



# ============================================================================
# Updated Training Function
# ============================================================================
def train_epoch(model, loader, optimizer, scheduler, device, scaler, grad_accum_steps, criterion):
    model.train()
    total_loss = 0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc="Training", leave=False)
    for step, batch in enumerate(pbar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        targets = batch['target'].to(device)

        if scaler:
            with torch.cuda.amp.autocast():
                outputs = model(input_ids, attention_mask)
                loss = criterion(outputs, targets)
                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % grad_accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
        else:
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, targets)
            loss = loss / grad_accum_steps
            loss.backward()

            if (step + 1) % grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        total_loss += loss.item() * grad_accum_steps
        pbar.set_postfix({'loss': f'{loss.item() * grad_accum_steps:.4f}'})

    return total_loss / len(loader)


# ============================================================================
# Updated Validation Function
# ============================================================================
def validate(model, loader, device, criterion):
    model.eval()
    all_preds = []
    all_targets = []
    total_loss = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc="Validating", leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            targets = batch['target'].to(device)

            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, targets)

            total_loss += loss.item()
            all_preds.extend(outputs.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # Calculate metrics in log space
    mse = np.mean((all_preds - all_targets) ** 2)
    mae = np.mean(np.abs(all_preds - all_targets))

    # Calculate SMAPE in original price space
    smape = calculate_smape(all_preds, all_targets)

    avg_loss = total_loss / len(loader)

    return all_preds, all_targets, avg_loss, mse, mae, smape




# ============================================================================
# MAIN TRAINING LOOP (Updated Section)
# ============================================================================
print("\n" + "="*80)
print("FINE-TUNING TRANSFORMER MODEL WITH SMAPE LOSS")
print("="*80 + "\n")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(CONFIG['model_name'])
print(f"✅ Loaded tokenizer: {CONFIG['model_name']}")

# Prepare datasets
train_texts = train_df[CONFIG['text_column']].fillna('').astype(str).tolist()
val_texts = val_df[CONFIG['text_column']].fillna('').astype(str).tolist()
test_texts = test_df[CONFIG['text_column']].fillna('').astype(str).tolist()

train_targets = train_df['log_price'].values
val_targets = val_df['log_price'].values

train_dataset = PriceDataset(train_texts, train_targets, tokenizer, CONFIG['max_length'])
val_dataset = PriceDataset(val_texts, val_targets, tokenizer, CONFIG['max_length'])
test_dataset = PriceDataset(test_texts, np.zeros(len(test_texts)), tokenizer, CONFIG['max_length'])

train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'] * 2, shuffle=False, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'] * 2, shuffle=False, num_workers=2)

# Initialize model
model = TransformerPricePredictor(
    CONFIG['model_name'],
    pooling=CONFIG['pooling'],
    dropout=CONFIG['dropout'],
    freeze_layers=CONFIG['freeze_layers']
).to(device)

print(f"✅ Model loaded: {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")
print(f"✅ Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M")

# Initialize SMAPE loss function
criterion = SMAPELoss()
print("✅ Using SMAPE Loss Function")

# Optimizer and scheduler
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=CONFIG['learning_rate'],
    weight_decay=CONFIG['weight_decay']
)

total_steps = len(train_loader) * CONFIG['epochs'] // CONFIG['gradient_accumulation_steps']
warmup_steps = int(total_steps * CONFIG['warmup_ratio'])

if CONFIG['scheduler'] == 'linear':
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
else:
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

scaler = torch.cuda.amp.GradScaler() if CONFIG['use_fp16'] else None

print(f"✅ Total training steps: {total_steps}")
print(f"✅ Warmup steps: {warmup_steps}")

# Training loop
best_smape = float('inf')
history = {'train_loss': [], 'val_loss': [], 'val_smape': [], 'val_mse': [], 'val_mae': []}

for epoch in range(CONFIG['epochs']):
    print(f"\n{'='*80}")
    print(f"Epoch {epoch + 1}/{CONFIG['epochs']}")
    print(f"{'='*80}")

    # Train
    train_loss = train_epoch(
        model, train_loader, optimizer, scheduler, device, scaler,
        CONFIG['gradient_accumulation_steps'], criterion
    )

    # Validate
    val_preds, val_targets, val_loss, val_mse, val_mae, val_smape = validate(
        model, val_loader, device, criterion
    )

    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['val_smape'].append(val_smape)
    history['val_mse'].append(val_mse)
    history['val_mae'].append(val_mae)

    print(f"\n📊 Results:")
    print(f"  Train Loss (SMAPE): {train_loss:.4f}")
    print(f"  Val Loss (SMAPE): {val_loss:.4f}")
    print(f"  Val MSE (log): {val_mse:.4f}")
    print(f"  Val MAE (log): {val_mae:.4f}")
    print(f"  Val SMAPE (price): {val_smape:.4f}")

    # Save best model
    if val_smape < best_smape:
        best_smape = val_smape
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'smape': val_smape,
            'config': CONFIG
        }, f'{PROJECT_DIR}/best_fine_electra.pt')
        print(f"  ✅ New best model saved! SMAPE: {val_smape:.4f}")

print(f"\n{'='*80}")
print(f"🏆 BEST VALIDATION SMAPE: {best_smape:.4f}")
print(f"{'='*80}")

# ============================================================================
# STEP 10: Load Best Model and Evaluate on Validation Set
# ============================================================================
print("\nLoading best model for validation evaluation...")

# Load tokenizer (if not already loaded)
if 'tokenizer' not in locals():
    tokenizer = AutoTokenizer.from_pretrained(CONFIG['model_name'])
    print(f"✅ Loaded tokenizer: {CONFIG['model_name']}")

# Load validation data and create DataLoader (if not already loaded)
if 'val_df' not in locals():
    val_df = pd.read_csv(VAL_CSV)
    val_texts = val_df[CONFIG['text_column']].fillna('').astype(str).tolist()
    val_targets = val_df['log_price'].values
    val_dataset = PriceDataset(val_texts, val_targets, tokenizer, CONFIG['max_length'])
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'] * 2, shuffle=False, num_workers=2)
    print(f"✅ Loaded validation data: {len(val_df)}")


# Initialize model (if not already initialized)
if 'model' not in locals():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TransformerPricePredictor(
        CONFIG['model_name'],
        pooling=CONFIG['pooling'],
        dropout=CONFIG['dropout'],
        freeze_layers=CONFIG['freeze_layers']
    ).to(device)
    print(f"✅ Model initialized: {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")


# Load the model state dictionary with weights_only=False
try:
    checkpoint = torch.load(f'{PROJECT_DIR}/best_model.pt', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Model state dictionary loaded.")

    # Evaluate on validation set
    print("\nEvaluating the best model on the validation set...")
    val_preds, val_targets, val_mse, val_mae, val_smape_log, val_smape_abs = validate(model, val_loader, device)

    print(f"\n📊 Validation Results (using best_model.pt):")
    print(f"  Val MSE (log): {val_mse:.4f}")
    print(f"  Val MAE (log): {val_mae:.4f}")
    print(f"  Val SMAPE (log price): {val_smape_log:.4f}")
    print(f"  Val SMAPE (absolute price): {val_smape_abs:.4f}")

except Exception as e:
    print(f"Error loading or evaluating model: {e}")


# Ensure validation data and predictions are available

# Define SMAPE Metric (copied from STEP 5)
def smape(y_true, y_pred):
    """Symmetric Mean Absolute Percentage Error"""
    denominator = (np.abs(y_true) + np.abs(y_pred))
    diff = np.abs(y_true - y_pred) / denominator
    diff[denominator == 0] = 0.0
    return 100 * np.mean(diff)

def smape_exp(y_true_log, y_pred_log):
    """SMAPE on exponentiated log predictions"""
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)
    return smape(y_true, y_pred)

# Define Validation Function (copied from STEP 8)
def validate(model, dataloader, device):
    model.eval()
    predictions = []
    targets = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validating'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            target = batch['target'].to(device)

            pred = model(input_ids, attention_mask)
            predictions.extend(pred.cpu().numpy())
            targets.extend(target.cpu().numpy())

    predictions = np.array(predictions)
    targets = np.array(targets)

    # Calculate SMAPE on the absolute price
    targets_abs = np.expm1(targets)
    predictions_abs = np.expm1(predictions)

    mse = np.mean((predictions - targets) ** 2)
    mae = np.mean(np.abs(predictions - targets))
    smape_score_log = smape_exp(targets, predictions)
    smape_score_abs = smape(targets_abs, predictions_abs)


    return predictions, targets, mse, mae, smape_score_log, smape_score_abs


if 'val_df' not in locals():
    print("Loading validation data...")
    val_df = pd.read_csv(VAL_CSV)
    val_texts = val_df[CONFIG['text_column']].fillna('').astype(str).tolist()
    val_targets = val_df['log_price'].values
    # Assuming tokenizer and CONFIG are already defined
    val_dataset = PriceDataset(val_texts, val_targets, tokenizer, CONFIG['max_length'])
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'] * 2, shuffle=False, num_workers=2)
    print(f"✅ Loaded validation data: {len(val_df)}")

if 'model' not in locals():
    print("Initializing model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TransformerPricePredictor(
        CONFIG['model_name'],
        pooling=CONFIG['pooling'],
        dropout=CONFIG['dropout'],
        freeze_layers=CONFIG['freeze_layers']
    ).to(device)
    print(f"✅ Model initialized: {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")

if 'checkpoint' not in locals():
    print("Loading model checkpoint...")
    # Load the model state dictionary with weights_only=False
    try:
        checkpoint = torch.load(f'{PROJECT_DIR}/best_model.pt', weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Model state dictionary loaded.")
    except Exception as e:
        print(f"Error loading model checkpoint: {e}")

# Check if validation data and loader are available, if not, load them.
if 'val_df' not in locals() or 'val_loader' not in locals():
    print("Loading validation data and creating DataLoader...")
    val_df = pd.read_csv(VAL_CSV)
    val_texts = val_df[CONFIG['text_column']].fillna('').astype(str).tolist()
    val_targets = val_df['log_price'].values
    # Assuming tokenizer and CONFIG are already defined
    val_dataset = PriceDataset(val_texts, val_targets, tokenizer, CONFIG['max_length'])
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'] * 2, shuffle=False, num_workers=2)
    print(f"✅ Loaded validation data and created DataLoader: {len(val_df)}")


if 'val_preds' not in locals() or 'val_targets' not in locals():
     print("\nRunning validation to get predictions and targets...")
     # Assuming validate function is defined
     val_preds, val_targets, _, _, _, _ = validate(model, val_loader, device)
     print("✅ Validation complete.")


# Display the exact SMAPE value from the checkpoint
if 'checkpoint' in locals() and 'smape' in checkpoint:
    print(f"Exact SMAPE from checkpoint: {checkpoint['smape']}")
else:
    print("Checkpoint or SMAPE value not available.")

# Recalculate absolute SMAPE from validation predictions
if 'val_targets' in locals() and 'val_preds' in locals():
    val_targets_abs_recalc = np.expm1(val_targets)
    val_preds_abs_recalc = np.expm1(val_preds)
    smape_abs_recalc = smape(val_targets_abs_recalc, val_preds_abs_recalc)
    print(f"Recalculated absolute SMAPE from val_preds: {smape_abs_recalc}")

    # Recalculate log SMAPE from validation predictions
    smape_log_recalc = smape_exp(val_targets, val_preds)
    print(f"Recalculated log SMAPE from val_preds: {smape_log_recalc}")
else:
    print("Validation predictions or targets not available for recalculation.")


#============================================================================
# STEP 11: Visualizations
# ============================================================================
print("\nCreating visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Plot 1: Training history
axes[0, 0].plot(history['train_loss'], label='Train Loss', marker='o')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Training Loss', fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# Plot 2: Validation SMAPE
axes[0, 1].plot(history['val_smape'], label='Val SMAPE', marker='o', color='red')
axes[0, 1].axhline(y=30, color='green', linestyle='--', label='Target (30)')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('SMAPE')
axes[0, 1].set_title('Validation SMAPE', fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.3)

# Plot 3: Predicted vs Actual
y_val_actual = np.expm1(val_targets)
val_preds_actual = np.expm1(val_preds)
axes[1, 0].scatter(y_val_actual, val_preds_actual, alpha=0.4, s=20)
axes[1, 0].plot([y_val_actual.min(), y_val_actual.max()],
                [y_val_actual.min(), y_val_actual.max()],
                'r--', lw=2, label='Perfect')
axes[1, 0].set_xlabel('Actual Price')
axes[1, 0].set_ylabel('Predicted Price')
axes[1, 0].set_title(f'Predicted vs Actual (SMAPE: {best_smape:.2f})', fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.3)

# Plot 4: Residuals
residuals = val_preds_actual - y_val_actual
axes[1, 1].hist(residuals, bins=50, color='coral', edgecolor='black', alpha=0.7)
axes[1, 1].axvline(x=0, color='red', linestyle='--', linewidth=2)
axes[1, 1].set_xlabel('Prediction Error')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].set_title('Residuals Distribution', fontweight='bold')
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f'{PROJECT_DIR}/finetuned_model_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

#============================================================================
# STEP 12: Save Results
# ============================================================================
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

# Save predictions
results_df = test_df.copy()
results_df['predicted_log_price'] = test_predictions
results_df['predicted_price'] = test_predictions_price

results_df.to_csv(f'{PROJECT_DIR}/finetuned_predictions_deberta_large.csv', index=False)
print(f"✅ Saved predictions: {PROJECT_DIR}/finetuned_predictions_deberta_large.csv")

# Save submission
if 'id' in test_df.columns:
    submission = pd.DataFrame({
        'id': test_df['id'],
        'price': test_predictions_price
    })
    submission.to_csv(f'{PROJECT_DIR}/finetuned_submission_deberta_large.csv', index=False)
    print(f"✅ Saved submission: {PROJECT_DIR}/finetuned_submission_deberta_large.csv")

print("\n" + "="*80)
print("✨ FINE-TUNING COMPLETE!")
print(f"🎯 Best Validation SMAPE: {best_smape:.4f}")
print(f"📦 Model: {CONFIG['model_name']}")
print(f"🎛️  Pooling: {CONFIG['pooling']}")
print("="*80)

# ============================================================================
# Load Best Model and Calculate Absolute Price SMAPE
# ============================================================================

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, AutoConfig
from tqdm.auto import tqdm

# Paths
PROJECT_DIR = '/content/drive/MyDrive/amazon_ml_challenge/dataset/cleaned/'
VAL_CSV = f'{PROJECT_DIR}/val_split_cleaned_further.csv'
MODEL_PATH = f'{PROJECT_DIR}/best_model.pt'

# ============================================================================
# Load checkpoint and config
# ============================================================================
print("Loading model checkpoint...")
# Set weights_only=False to allow loading the checkpoint
checkpoint = torch.load(MODEL_PATH, weights_only=False)
config = checkpoint['config']

print(f"✅ Model: {config['model_name']}")
print(f"✅ Pooling: {config['pooling']}")
print(f"✅ Saved SMAPE (log): {checkpoint['smape']:.4f}")


# ============================================================================
# Define model architecture (same as training)
# ============================================================================
class TransformerPricePredictor(nn.Module):
    def __init__(self, model_name, pooling='mean', dropout=0.1, freeze_layers=0):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.transformer = AutoModel.from_pretrained(model_name, config=self.config)
        self.pooling = pooling

        hidden_size = self.config.hidden_size
        if pooling == 'concat':
            hidden_size *= 3

        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )

    def pool_features(self, last_hidden_state, attention_mask):
        if self.pooling == 'cls':
            return last_hidden_state[:, 0]

        elif self.pooling == 'mean':
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            return sum_embeddings / sum_mask

        elif self.pooling == 'max':
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            last_hidden_state[input_mask_expanded == 0] = -1e9
            return torch.max(last_hidden_state, 1)[0]

        elif self.pooling == 'concat':
            cls = last_hidden_state[:, 0]

            input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            mean = sum_embeddings / sum_mask

            last_hidden_state_copy = last_hidden_state.clone()
            last_hidden_state_copy[input_mask_expanded == 0] = -1e9
            max_pool = torch.max(last_hidden_state_copy, 1)[0]

            return torch.cat([cls, mean, max_pool], dim=1)

    def forward(self, input_ids, attention_mask):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.pool_features(outputs.last_hidden_state, attention_mask)
        return self.regressor(pooled).squeeze(-1)

# ============================================================================
# Dataset class
# ============================================================================
class PriceDataset(Dataset):
    def __init__(self, texts, targets, tokenizer, max_length):
        self.texts = texts
        self.targets = targets
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        target = self.targets[idx]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'target': torch.tensor(target, dtype=torch.float)
        }

# ============================================================================
# SMAPE functions
# ============================================================================
def smape(y_true, y_pred):
    """Symmetric Mean Absolute Percentage Error"""
    denominator = (np.abs(y_true) + np.abs(y_pred))
    diff = np.abs(y_true - y_pred) / denominator
    diff[denominator == 0] = 0.0
    return 100 * np.mean(diff)

def smape_on_log(y_true_log, y_pred_log):
    """SMAPE calculated on log scale (what was optimized during training)"""
    return smape(y_true_log, y_pred_log)

def smape_on_price(y_true_log, y_pred_log):
    """SMAPE on absolute prices (exponentiated)"""
    y_true_price = np.expm1(y_true_log)
    y_pred_price = np.expm1(y_pred_log)
    return smape(y_true_price, y_pred_price)

# ============================================================================
# Load validation data
# ============================================================================
print("\nLoading validation data...")
val_df = pd.read_csv(VAL_CSV)


# Load validation data
# ============================================================================
print("\nLoading validation data...")
val_df = pd.read_csv(VAL_CSV)

# Check which price column exists
if 'price' in val_df.columns:
    y_val_actual_price = val_df['price'].values
    print(f"✅ Found 'price' column in validation set")
elif 'log_price' in val_df.columns:
    y_val_actual_price = np.expm1(val_df['log_price'].values)
    print(f"✅ Found 'log_price' column, converting to actual price")
else:
    print("⚠️ Available columns:", list(val_df.columns))
    raise ValueError("Neither 'price' nor 'log_price' found in validation CSV")

y_val_log = val_df['log_price'].values if 'log_price' in val_df.columns else np.log1p(val_df['price'].values)

print(f"Validation samples: {len(val_df)}")
print(f"Price range: ${y_val_actual_price.min():.2f} - ${y_val_actual_price.max():.2f}")
print(f"Mean price: ${y_val_actual_price.mean():.2f}")



# ============================================================================
# Load model and tokenizer
# ============================================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nUsing device: {device}")

tokenizer = AutoTokenizer.from_pretrained(config['model_name'])

model = TransformerPricePredictor(
    config['model_name'],
    pooling=config['pooling'],
    dropout=config['dropout'],
    freeze_layers=config.get('freeze_layers', 0)
).to(device)

# Load trained weights
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print("✅ Model loaded successfully!")

# ============================================================================
# Prepare validation dataset
# ============================================================================
val_texts = val_df[config['text_column']].fillna('').astype(str).tolist()
val_dataset = PriceDataset(val_texts, y_val_log, tokenizer, config['max_length'])
val_loader = DataLoader(val_dataset, batch_size=config['batch_size'] * 2, shuffle=False, num_workers=2)



# ============================================================================
# Generate predictions
# ============================================================================
print("\nGenerating predictions on validation set...")

predictions_log = []
targets_log = []

with torch.no_grad():
    for batch in tqdm(val_loader, desc='Predicting'):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        target = batch['target'].to(device)

        pred = model(input_ids, attention_mask)
        predictions_log.extend(pred.cpu().numpy())
        targets_log.extend(target.cpu().numpy())

predictions_log = np.array(predictions_log)
targets_log = np.array(targets_log)

# Convert to actual prices
predictions_price = np.expm1(predictions_log)
targets_price = np.expm1(targets_log)



# ============================================================================
# Calculate all metrics
# ============================================================================
print("\n" + "="*80)
print("VALIDATION RESULTS")
print("="*80)

# Log-scale SMAPE (what the model was trained on)
log_smape = smape_on_log(targets_log, predictions_log)
print(f"\n📊 SMAPE on LOG scale: {log_smape:.4f}")
print(f"   (This is what the model optimized during training)")

# Absolute price SMAPE (the real metric)
price_smape = smape_on_price(targets_log, predictions_log)
print(f"\n💰 SMAPE on ACTUAL PRICE: {price_smape:.4f}")
print(f"   (This is the real-world performance)")

# Additional metrics
mae_log = np.mean(np.abs(predictions_log - targets_log))
mae_price = np.mean(np.abs(predictions_price - targets_price))
mse_price = np.mean((predictions_price - targets_price) ** 2)
rmse_price = np.sqrt(mse_price)

print(f"\n📈 Additional Metrics:")
print(f"   MAE (log scale): {mae_log:.4f}")
print(f"   MAE (price): ${mae_price:.2f}")
print(f"   RMSE (price): ${rmse_price:.2f}")

# Percentage error stats
percentage_errors = np.abs((predictions_price - targets_price) / targets_price) * 100
print(f"\n📊 Percentage Error Statistics:")
print(f"   Mean: {percentage_errors.mean():.2f}%")
print(f"   Median: {np.median(percentage_errors):.2f}%")
print(f"   90th percentile: {np.percentile(percentage_errors, 90):.2f}%")

print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"🎯 Your DeBERTa model achieved:")
print(f"   - Log SMAPE: {log_smape:.4f}")
print(f"   - Price SMAPE: {price_smape:.4f}")
print(f"   - Average error: ${mae_price:.2f}")
print("="*80)



# ============================================================================
# Visualizations
# ============================================================================
import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Plot 1: Predicted vs Actual (absolute prices)
axes[0, 0].scatter(targets_price, predictions_price, alpha=0.4, s=20)
axes[0, 0].plot([targets_price.min(), targets_price.max()],
                [targets_price.min(), targets_price.max()],
                'r--', lw=2, label='Perfect prediction')
axes[0, 0].set_xlabel('Actual Price ($)', fontsize=12)
axes[0, 0].set_ylabel('Predicted Price ($)', fontsize=12)
axes[0, 0].set_title(f'Predicted vs Actual Price\n(SMAPE: {price_smape:.2f})', fontsize=14, fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# Plot 2: Residuals distribution (absolute prices)
residuals_price = predictions_price - targets_price
axes[0, 1].hist(residuals_price, bins=50, color='coral', edgecolor='black', alpha=0.7)
axes[0, 1].axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero error')
axes[0, 1].set_xlabel('Prediction Error ($)', fontsize=12)
axes[0, 1].set_ylabel('Frequency', fontsize=12)
axes[0, 1].set_title('Residuals Distribution', fontsize=14, fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.3)

# Plot 3: Error by price range
price_bins = np.percentile(targets_price, [0, 25, 50, 75, 100])
bin_labels = ['Q1', 'Q2', 'Q3', 'Q4']
price_groups = np.digitize(targets_price, price_bins[1:-1])
errors_by_bin = [percentage_errors[price_groups == i].mean() for i in range(4)]

axes[1, 0].bar(bin_labels, errors_by_bin, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
axes[1, 0].set_xlabel('Price Quartile', fontsize=12)
axes[1, 0].set_ylabel('Mean Absolute Error (%)', fontsize=12)
axes[1, 0].set_title('Error by Price Range', fontsize=14, fontweight='bold')
axes[1, 0].grid(axis='y', alpha=0.3)

# Plot 4: Cumulative error distribution
sorted_errors = np.sort(percentage_errors)
cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors) * 100

axes[1, 1].plot(sorted_errors, cumulative, linewidth=2)
axes[1, 1].axvline(x=20, color='red', linestyle='--', label='20% error', alpha=0.7)
axes[1, 1].axhline(y=90, color='green', linestyle='--', label='90% of samples', alpha=0.7)
axes[1, 1].set_xlabel('Absolute Percentage Error (%)', fontsize=12)
axes[1, 1].set_ylabel('Cumulative % of Samples', fontsize=12)
axes[1, 1].set_title('Cumulative Error Distribution', fontsize=14, fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f'{PROJECT_DIR}/validation_price_smape_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\n✅ Visualization saved: {PROJECT_DIR}/validation_price_smape_analysis.png")



# ============================================================================
# Save detailed results
# ============================================================================
results_df = val_df.copy()
results_df['predicted_log_price'] = predictions_log
results_df['predicted_price'] = predictions_price
results_df['actual_price'] = targets_price
results_df['absolute_error'] = np.abs(predictions_price - targets_price)
results_df['percentage_error'] = percentage_errors

results_df.to_csv(f'{PROJECT_DIR}/validation_detailed_results.csv', index=False)
print(f"✅ Detailed results saved: {PROJECT_DIR}/validation_detailed_results.csv")

# Show some examples
print("\n" + "="*80)
print("SAMPLE PREDICTIONS (First 10)")
print("="*80)
print(f"{'Actual Price':<15} {'Predicted Price':<15} {'Error':<10} {'% Error':<10}")
print("-" * 80)
for i in range(min(20, len(targets_price))):
    actual = targets_price[i]
    pred = predictions_price[i]
    error = pred - actual
    pct_error = abs(error) / actual * 100
    print(f"${actual:>12.2f}  ${pred:>12.2f}  ${error:>8.2f}  {pct_error:>6.2f}%")

#============================================================================
# STEP 12: Save Results
# ============================================================================
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

# Save predictions
results_df = test_df.copy()
results_df['predicted_log_price'] = test_predictions
results_df['predicted_price'] = test_predictions_price

results_df.to_csv(f'{PROJECT_DIR}/finetuned_predictions.csv', index=False)
print(f"✅ Saved predictions: {PROJECT_DIR}/finetuned_predictions.csv")

# Save submission
if 'id' in test_df.columns:
    submission = pd.DataFrame({
        'id': test_df['id'],
        'price': test_predictions_price
    })
    submission.to_csv(f'{PROJECT_DIR}/finetuned_submission.csv', index=False)
    print(f"✅ Saved submission: {PROJECT_DIR}/finetuned_submission.csv")

print("\n" + "="*80)
print("✨ FINE-TUNING COMPLETE!")
print(f"🎯 Best Validation SMAPE: {best_smape:.4f}")
print(f"📦 Model: {CONFIG['model_name']}")
print(f"🎛️  Pooling: {CONFIG['pooling']}")
print("="*80)


# ============================================================================
# CORRECTED SMAPE CALCULATION
# ============================================================================

import numpy as np
import pandas as pd

# Your existing data (already loaded)
# predictions_price and targets_price should already exist from previous code

print("="*80)
print("CORRECTED SMAPE CALCULATION")
print("="*80)

def smape_corrected(y_true, y_pred):
    """
    Corrected SMAPE formula
    SMAPE = 100 * mean(|y_true - y_pred| / ((|y_true| + |y_pred|) / 2))
    """
    numerator = np.abs(y_true - y_pred)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2

    # Handle zero denominators
    mask = denominator != 0
    smape_values = np.zeros_like(numerator)
    smape_values[mask] = numerator[mask] / denominator[mask]

    return 100 * np.mean(smape_values)

def smape_original(y_true, y_pred):
    """
    Original SMAPE (the one that was giving weird results)
    """
    numerator = np.abs(y_true - y_pred)
    denominator = np.abs(y_true) + np.abs(y_pred)

    mask = denominator != 0
    smape_values = np.zeros_like(numerator)
    smape_values[mask] = numerator[mask] / denominator[mask]

    return 100 * np.mean(smape_values)

def mape(y_true, y_pred):
    """
    Mean Absolute Percentage Error
    """
    mask = y_true != 0
    return 100 * np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))

def wmape(y_true, y_pred):
    """
    Weighted Mean Absolute Percentage Error
    Often more reliable than SMAPE
    """
    return 100 * np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))

# Calculate all metrics
print("\n📊 PRICE PREDICTION METRICS:")
print("-" * 80)

smape_orig = smape_original(targets_price, predictions_price)
smape_corr = smape_corrected(targets_price, predictions_price)
mape_score = mape(targets_price, predictions_price)
wmape_score = wmape(targets_price, predictions_price)
mae = np.mean(np.abs(predictions_price - targets_price))
rmse = np.sqrt(np.mean((predictions_price - targets_price) ** 2))

print(f"SMAPE (original formula):     {smape_orig:.4f}%")
print(f"SMAPE (corrected formula):    {smape_corr:.4f}%")
print(f"MAPE:                         {mape_score:.4f}%")
print(f"WMAPE:                        {wmape_score:.4f}%")
print(f"MAE:                          ${mae:.2f}")
print(f"RMSE:                         ${rmse:.2f}")

print("\n📊 PRICE STATISTICS:")
print("-" * 80)
print(f"Mean actual price:            ${targets_price.mean():.2f}")
print(f"Median actual price:          ${np.median(targets_price):.2f}")
print(f"Mean predicted price:         ${predictions_price.mean():.2f}")
print(f"Median predicted price:       ${np.median(predictions_price):.2f}")

print("\n📊 ERROR ANALYSIS:")
print("-" * 80)
errors = predictions_price - targets_price
abs_errors = np.abs(errors)
pct_errors = 100 * abs_errors / targets_price

print(f"Mean error (bias):            ${errors.mean():.2f}")
print(f"Mean absolute error:          ${abs_errors.mean():.2f}")
print(f"Median absolute error:        ${np.median(abs_errors):.2f}")
print(f"Max absolute error:           ${abs_errors.max():.2f}")
print(f"\nMean % error:                 {pct_errors.mean():.2f}%")
print(f"Median % error:               {np.median(pct_errors):.2f}%")
print(f"% predictions within 20%:     {(pct_errors <= 20).mean() * 100:.2f}%")
print(f"% predictions within 30%:     {(pct_errors <= 30).mean() * 100:.2f}%")
print(f"% predictions within 50%:     {(pct_errors <= 50).mean() * 100:.2f}%")

print("\n" + "="*80)
print("🎯 FINAL VERDICT")
print("="*80)

if smape_corr < 30:
    verdict = "🎉 EXCELLENT! You've achieved the target!"
elif smape_corr < 40:
    verdict = "💪 VERY GOOD! Close to target."
elif smape_corr < 50:
    verdict = "👍 GOOD! Reasonable performance."
else:
    verdict = "📊 Room for improvement."

print(f"\n{verdict}")
print(f"Corrected SMAPE: {smape_corr:.2f}%")
print(f"WMAPE (often more reliable): {wmape_score:.2f}%")
print("="*80)

# ============================================================================
# VISUALIZATION OF ERROR DISTRIBUTION
# ============================================================================
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Plot 1: Error by price bins
price_ranges = [
    (0, 20, '$0-20'),
    (20, 50, '$20-50'),
    (50, 100, '$50-100'),
    (100, 500, '$100-500'),
    (500, float('inf'), '$500+')
]

bin_smapes = []
bin_labels = []
bin_counts = []

for min_p, max_p, label in price_ranges:
    mask = (targets_price >= min_p) & (targets_price < max_p)
    if mask.sum() > 0:
        bin_smape = smape_corrected(targets_price[mask], predictions_price[mask])
        bin_smapes.append(bin_smape)
        bin_labels.append(f"{label}\n(n={mask.sum()})")
        bin_counts.append(mask.sum())

axes[0, 0].bar(range(len(bin_labels)), bin_smapes, color='skyblue', edgecolor='black')
axes[0, 0].set_xticks(range(len(bin_labels)))
axes[0, 0].set_xticklabels(bin_labels)
axes[0, 0].set_ylabel('SMAPE (%)', fontsize=11)
axes[0, 0].set_title('SMAPE by Price Range', fontsize=13, fontweight='bold')
axes[0, 0].axhline(y=30, color='r', linestyle='--', label='Target (30%)', alpha=0.7)
axes[0, 0].legend()
axes[0, 0].grid(axis='y', alpha=0.3)

# Plot 2: Predicted vs Actual with error bands
axes[0, 1].scatter(targets_price, predictions_price, alpha=0.4, s=20)
max_price = max(targets_price.max(), predictions_price.max())
axes[0, 1].plot([0, max_price], [0, max_price], 'r--', lw=2, label='Perfect')
axes[0, 1].plot([0, max_price], [0, max_price * 1.2], 'g--', alpha=0.5, label='+20%')
axes[0, 1].plot([0, max_price], [0, max_price * 0.8], 'g--', alpha=0.5, label='-20%')
axes[0, 1].set_xlabel('Actual Price ($)', fontsize=11)
axes[0, 1].set_ylabel('Predicted Price ($)', fontsize=11)
axes[0, 1].set_title(f'Predicted vs Actual\n(SMAPE: {smape_corr:.2f}%)', fontsize=13, fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.3)

# Plot 3: Distribution of percentage errors
axes[1, 0].hist(pct_errors, bins=50, color='coral', edgecolor='black', alpha=0.7)
axes[1, 0].axvline(x=np.median(pct_errors), color='blue', linestyle='--',
                   label=f'Median: {np.median(pct_errors):.1f}%', linewidth=2)
axes[1, 0].axvline(x=pct_errors.mean(), color='red', linestyle='--',
                   label=f'Mean: {pct_errors.mean():.1f}%', linewidth=2)
axes[1, 0].set_xlabel('Absolute Percentage Error (%)', fontsize=11)
axes[1, 0].set_ylabel('Frequency', fontsize=11)
axes[1, 0].set_title('Distribution of Percentage Errors', fontsize=13, fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.3)
axes[1, 0].set_xlim(0, min(200, pct_errors.max()))

# Plot 4: Comparison of metrics
metrics_names = ['SMAPE\n(corrected)', 'MAPE', 'WMAPE']
metrics_values = [smape_corr, mape_score, wmape_score]
colors_bars = ['#1f77b4', '#ff7f0e', '#2ca02c']

bars = axes[1, 1].bar(metrics_names, metrics_values, color=colors_bars, edgecolor='black')
axes[1, 1].axhline(y=30, color='r', linestyle='--', label='Target (30%)', linewidth=2)
axes[1, 1].set_ylabel('Error (%)', fontsize=11)
axes[1, 1].set_title('Comparison of Error Metrics', fontsize=13, fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar, value in zip(bars, metrics_values):
    height = bar.get_height()
    axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.1f}%',
                    ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig(f'{PROJECT_DIR}/corrected_smape_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\n✅ Corrected analysis saved: {PROJECT_DIR}/corrected_smape_analysis.png")


# ============================================================================
# STEP 9.5: Run Inference on Test Set
# ============================================================================
print("\n" + "="*80)
print("RUNNING INFERENCE ON TEST SET")
print("="*80 + "\n")

# Ensure test data and loader are available, if not, load them.
if 'test_df' not in locals() or 'test_loader' not in locals():
    print("Loading test data and creating DataLoader...")
    test_df = pd.read_csv(TEST_CSV)
    # Assuming tokenizer and CONFIG are already defined
    test_texts = test_df[CONFIG['text_column']].fillna('').astype(str).tolist()
    # Create a dummy target for the test set as we don't have true labels
    test_targets_dummy = np.zeros(len(test_texts))
    test_dataset = PriceDataset(test_texts, test_targets_dummy, tokenizer, CONFIG['max_length'])
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'] * 2, shuffle=False, num_workers=2)
    print(f"✅ Loaded test data and created DataLoader: {len(test_df)}")

# Ensure model is loaded and on the correct device
if 'model' not in locals():
    print("Initializing and loading model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TransformerPricePredictor(
        CONFIG['model_name'],
        pooling=CONFIG['pooling'],
        dropout=CONFIG['dropout'],
        freeze_layers=CONFIG['freeze_layers']
    ).to(device)
    # Assuming checkpoint is loaded and contains model_state_dict
    try:
        checkpoint = torch.load(f'{PROJECT_DIR}/best_model.pt', weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Model state dictionary loaded.")
    except Exception as e:
        print(f"Error loading model checkpoint: {e}")

model.eval() # Set the model to evaluation mode

# Generate predictions on test set
print("\nGenerating predictions on test set...")
test_predictions_log = []

with torch.no_grad():
    for batch in tqdm(test_loader, desc='Predicting on Test Set'):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)

        pred = model(input_ids, attention_mask)
        test_predictions_log.extend(pred.cpu().numpy())

test_predictions_log = np.array(test_predictions_log)

# Convert log predictions back to absolute prices
test_predictions_price = np.expm1(test_predictions_log)

print("✅ Inference on test set complete.")

# ============================================================================
# Save Test Predictions
# ============================================================================
print("\n" + "="*80)
print("SAVING TEST PREDICTIONS")
print("="*80)

# Create a DataFrame for submission
submission_df = pd.DataFrame({
    'sample_id': test_df['sample_id'],
    'price': test_predictions_price
})

submission_path = f'{PROJECT_DIR}test_predictions.csv'
submission_df.to_csv(submission_path, index=False)

print(f"✅ Test predictions saved to: {submission_path}")

