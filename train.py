import torch
from torch import nn

from lenet import LeNet
from data import get_train_test_loaders


# Define constants
EPOCHS = 50
LR = 0.001
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Initialize training util
torch.device(DEVICE)
model = LeNet().to(DEVICE)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
train, test = get_train_test_loaders()

# Train
print(f'Training LeNet using {DEVICE}')
for epoch in range(EPOCHS):
    for batch, (inputs, targets) in enumerate(train):
        if DEVICE == 'cuda':
            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    print(f'Epoch [{epoch+1}/{EPOCHS}], Loss: {loss.item():.4f}')

total = 0
total_loss = 0.0
correct = 0

with torch.no_grad():
    for batch, (inputs, targets) in enumerate(test):
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        outputs = model(inputs)
        
        # Calculate metrics here
        loss = loss_fn(outputs, targets)
        total_loss += loss.item()
        
        # Get predictions
        _, predicted = torch.max(outputs, 1)
        total += targets.size(0)
        correct += (predicted == targets).sum().item()
        
accuracy = 100. * correct / total
avg_loss = total_loss / len(test)
print(f'Test Accuracy: {accuracy:.2f}% ({correct}/{total})')
print(f'Test Loss: {avg_loss:.4f}')