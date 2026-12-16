import struct
import numpy as np
import torch

# Carga el archivo de pesos (ajusta la ruta si se llama generator.pth o generator.zip)
state_dict = torch.load("ref/networks/generator.zip", map_location="cpu")
if "state_dict" in state_dict:
    state_dict = state_dict["state_dict"]

with open("weights/weights_fp16.bin", "wb") as f:
    # Escribimos la cantidad total de tensores
    f.write(struct.pack("<I", len(state_dict)))
    
    for name, tensor in state_dict.items():
        # Convertimos a FP16 contiguo en memoria
        arr = tensor.detach().cpu().half().numpy()
        name_bytes = name.encode("utf-8")
        
        # 1. Longitud del nombre + nombre
        f.write(struct.pack("<I", len(name_bytes)))
        f.write(name_bytes)
        
        # 2. Número de dimensiones + cada dimensión (uint32)
        f.write(struct.pack("<I", arr.ndim))
        for dim in arr.shape:
            f.write(struct.pack("<I", dim))
            
        # 3. Datos crudos en FP16 (2 bytes por elemento)
        f.write(arr.tobytes())
        print(f"{name:45s} | shape={str(arr.shape):20s} | {arr.nbytes/1024:.1f} KB")

print("Listo: weights_fp16.bin generado.")

