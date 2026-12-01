from model import Transolver_Irregular_Mesh
from model import Transolver_Irregular_Mesh_fno, Fno_Mesh
def get_model(args):
    model_dict = {
        'Transolver_Irregular_Mesh': Transolver_Irregular_Mesh, # for PDEs in 1D space or in unstructured meshes
        'Transolver_Irregular_Mesh_fno': Transolver_Irregular_Mesh_fno, # for PDEs in 1D space or in unstructured meshes
        'Fno_Mesh': Fno_Mesh, # for PDEs in 2D space or in structured meshes
    }
    return model_dict[args.model]
