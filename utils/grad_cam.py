import torch
import torch.nn.functional as F
import numpy as np
import cv2

class GradCAM:
    """
    Hooks directly into PyTorch's backward-gradients to paint a highly
    saturated Heatmap targeting exact MRI pixels triggering the 'Positive' (Glioblastoma) diagnosis.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)
        
    def save_activation(self, module, input, output):
        self.activations = output
        
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
        
    def __call__(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = torch.argmax(output).item()
            
        # Target for backprop
        score = output[:, class_idx].squeeze()
        score.backward(retain_graph=True)
        
        # Calculate Grad-CAM
        b, k, u, v = self.gradients.size()
        alpha = self.gradients.view(b, k, -1).mean(2)
        
        weights = alpha.view(b, k, 1, 1)
        activations = self.activations
        
        cam = (weights * activations).sum(1, keepdim=True)
        cam = F.relu(cam)
        
        # Normalize between 0-255
        cam = cam - cam.min()
        cam_max = cam.max() or 1e-8
        cam = cam / cam_max
        cam = cam * 255.0
        
        # Resize to input dimensions for mapping over Brain MRI
        cam = cam.squeeze().cpu().detach().numpy()
        cam = cv2.resize(cam, (input_tensor.size(3), input_tensor.size(2)))
        
        # Return heatmap targeting tumor regions
        return cam, output
