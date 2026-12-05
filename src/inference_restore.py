"""Restore frozen native models without invoking EASE's training constructor."""
import torch
from recbole.model.abstract_recommender import GeneralRecommender
from recbole.utils import get_model


def restore_for_inference(model_name,config,dataset,checkpoint):
    model_class=get_model(model_name)
    if model_name=="EASE":
        other=checkpoint.get("other_parameter") or {}
        if not {"interaction_matrix","item_similarity"}.issubset(other):
            raise ValueError("The EASE checkpoint is missing its learned matrices.")
        # Native EASE.__init__ fits a matrix inverse. Restore its native prediction class
        # from the base skeleton and saved state instead of solving the model again.
        model=model_class.__new__(model_class)
        GeneralRecommender.__init__(model,config,dataset)
        model.dummy_param=torch.nn.Parameter(torch.zeros_like(checkpoint["state_dict"]["dummy_param"],device="cpu"))
        model.other_parameter_name=["interaction_matrix","item_similarity"]
        model.interaction_matrix=None
        model.item_similarity=None
    else:
        model=model_class(config,dataset)
    model.load_state_dict(checkpoint["state_dict"])
    model.load_other_parameter(checkpoint.get("other_parameter"))
    return model.to("cpu").eval()
