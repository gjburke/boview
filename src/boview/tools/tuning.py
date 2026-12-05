from ultralytics import YOLO


def tune_model(
    base_model: str, dataset_yaml: str, args_yaml: str | None = None
) -> YOLO:
    """Tunes a base model given dataset and yaml representation

    Args:
        base_model: path to the base model .pt
        dataset_yaml: path to the dataset's yaml file
        args_yaml: path to the training run's yaml configuration
            defaults to None, which uses Ultralytics defaults

    Returns:
        model: the final tuned YOLO model
    """
    model = YOLO(base_model)
    model.train(data=dataset_yaml, cfg=args_yaml)

    return model
