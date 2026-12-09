"""Train a caller-built classifier, resume, inspect reports and plot loss."""

import tempfile

from klygo import files, graphics, reports, training


def main():
    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        print('Install Torch to run this example: pip install "klygo[torch]"')
        return

    torch.manual_seed(12)
    inputs = torch.randn(15, 3)
    targets = (inputs.sum(dim=1) > 0).long()
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=4)

    def build():
        model = torch.nn.Linear(3, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 2, 0.5)
        return model, optimizer, scheduler

    def validate(model, loader, *, criterion, device):
        correct, samples = 0, 0
        for inputs, targets in loader:
            predictions = model(inputs.to(device))
            correct += int((predictions.argmax(dim=1) == targets.to(device)).sum())
            samples += len(targets)
        return {"accuracy": correct / samples}

    with tempfile.TemporaryDirectory() as temporary:
        output = files.path(temporary) / "classification"
        model, optimizer, scheduler = build()
        training.torch.train(
            model,
            loader,
            optimizer,
            criterion=torch.nn.CrossEntropyLoss(),
            scheduler=scheduler,
            val_loader=loader,
            validation_step=validate,
            metadata={
                "task": "Classification",
                "names": {0: "negative", 1: "positive"},
            },
            monitor="accuracy",
            mode="max",
            epochs=2,
            output=output,
            device="cpu",
            verbose=False,
        )
        model, optimizer, scheduler = build()
        report = training.torch.train(
            model,
            loader,
            optimizer,
            criterion=torch.nn.CrossEntropyLoss(),
            scheduler=scheduler,
            val_loader=loader,
            validation_step=validate,
            monitor="accuracy",
            epochs=3,
            resume=output / "weights/last.pth",
            output=output,
            device="cpu",
            verbose=False,
        )
        print("Completed epochs:", report["history"]["epoch"])
        print("Best epoch:", report["best_epoch"])
        print("Best metrics:", report["best_metrics"])
        grouped = reports.aggregate_runs(
            {"classifier": [report]}, metric_names=("accuracy",)
        )
        graphics.curves(
            grouped,
            metric="loss",
            split="train",
            show=False,
            save_path=output / "loss.png",
        )
        print(
            "The native run contains:",
            [path.name for path in files.list_entries(output)],
        )


if __name__ == "__main__":
    main()
