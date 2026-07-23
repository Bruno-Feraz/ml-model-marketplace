"""
Predictor - Inferenza unificata per diversi framework
"""

import numpy as np
from typing import Any, Dict, List


class Predictor:
    """Gestisce predizioni per diversi framework ML"""
    
    def predict(
        self,
        model: Any,
        data: List[List[float]],
        return_probabilities: bool = False
    ) -> Dict[str, Any]:
        """
        Predizione unificata
        
        Args:
            model: Modello caricato
            data: Input data (2D array)
            return_probabilities: Se True, ritorna probabilità
            
        Returns:
            Dict con predictions e opzionalmente probabilities
        """
        
        X = np.array(data)
        result = {}
        
        # Detect framework
        model_type = type(model).__module__
        
        # Scikit-learn
        if 'sklearn' in model_type:
            predictions = model.predict(X)
            result['predictions'] = predictions.tolist()
            
            if return_probabilities and hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(X)
                result['probabilities'] = probabilities.tolist()
        
        # TensorFlow/Keras
        elif 'tensorflow' in model_type or 'keras' in model_type:
            predictions = model.predict(X)
            
            # Se classificazione con softmax
            if predictions.shape[-1] > 1:
                result['predictions'] = np.argmax(predictions, axis=-1).tolist()
                if return_probabilities:
                    result['probabilities'] = predictions.tolist()
            else:
                result['predictions'] = predictions.flatten().tolist()
        
        # PyTorch
        elif 'torch' in model_type:
            import torch
            
            model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X)
                outputs = model(X_tensor)
                
                if outputs.dim() > 1 and outputs.shape[-1] > 1:
                    # Classification
                    predictions = torch.argmax(outputs, dim=-1)
                    result['predictions'] = predictions.tolist()
                    
                    if return_probabilities:
                        probs = torch.softmax(outputs, dim=-1)
                        result['probabilities'] = probs.tolist()
                else:
                    # Regression
                    result['predictions'] = outputs.flatten().tolist()
        
        # ONNX
        elif 'onnxruntime' in model_type:
            input_name = model.get_inputs()[0].name
            outputs = model.run(None, {input_name: X.astype(np.float32)})
            
            predictions = outputs[0]
            
            if predictions.ndim > 1 and predictions.shape[-1] > 1:
                result['predictions'] = np.argmax(predictions, axis=-1).tolist()
                if return_probabilities:
                    result['probabilities'] = predictions.tolist()
            else:
                result['predictions'] = predictions.flatten().tolist()
        
        else:
            raise ValueError(f"Framework non supportato: {model_type}")
        
        return result
    
    def batch_predict(
        self,
        model: Any,
        data: List[List[float]],
        batch_size: int = 32
    ) -> List[Any]:
        """Predizione batch con batching"""
        
        X = np.array(data)
        predictions = []
        
        for i in range(0, len(X), batch_size):
            batch = X[i:i + batch_size]
            batch_preds = self.predict(model, batch.tolist())
            predictions.extend(batch_preds['predictions'])
        
        return predictions
