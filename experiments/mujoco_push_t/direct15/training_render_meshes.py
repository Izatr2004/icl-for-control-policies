"""Software training images at 96 px with a lower detail level for robot meshes."""
import copy

import mujoco
import numpy as np


class TrainingRenderMeshes:
    def __init__(self, world, cell_size=.003):
        self.world = world
        self.display_model = copy.copy(world.model)
        if np.shares_memory(world.model.mesh_face,self.display_model.mesh_face):
            raise RuntimeError("Training display meshes must be independent of the dynamics model")
        self.meshes = []
        self.renderer = None
        self.simplified = False
        for mesh in range(world.model.nmesh):
            self.reduce_mesh(mesh,cell_size)

    def reduce_mesh(self, mesh, cell_size):
        src, dest = self.world.model, self.display_model
        count = src.mesh_facenum[mesh]
        if count < 350:
            return
        begin = src.mesh_faceadr[mesh]
        faces = slice(begin,begin+count)
        first = src.mesh_vertadr[mesh]
        vertices = src.mesh_vert[first:first+src.mesh_vertnum[mesh]].astype(np.float64)
        cells = np.rint((vertices-vertices.min(axis=0))/cell_size).astype(np.int32)
        _, inverse = np.unique(cells,axis=0,return_inverse=True)
        counts = np.bincount(inverse)
        centers = np.column_stack([np.bincount(inverse,weights=x)/counts for x in vertices.T])
        distances = np.square(centers[inverse]-vertices).sum(axis=1)
        order = np.lexsort((distances,inverse))
        representatives = order[np.r_[True,np.diff(inverse[order])!=0]]
        triangles = representatives[inverse][src.mesh_face[faces]]
        canonical = np.sort(triangles,axis=1)
        kept = np.flatnonzero((canonical[:,0]!=canonical[:,1]) & (canonical[:,1]!=canonical[:,2]))
        _, unique = np.unique(canonical[kept],axis=0,return_index=True)
        kept = np.sort(kept[unique])
        if len(kept)<4 or len(kept)==count:
            return
        out = slice(begin,begin+len(kept))
        dest.mesh_facenum[mesh] = len(kept)
        dest.mesh_face[out] = triangles[kept]
        dest.mesh_facenormal[out] = src.mesh_facenormal[faces][kept]
        dest.mesh_facetexcoord[out] = src.mesh_facetexcoord[faces][kept]
        self.meshes.append(mesh)

    def select(self, simplified):
        if self.world._renderer is None:
            self.world._initialize_renderer()
        renderer = self.world._renderer
        if self.renderer is not renderer:
            self.renderer, self.simplified = renderer, False
        if self.simplified == simplified:
            return
        renderer._gl_context.make_current()
        model = self.display_model if simplified else self.world.model
        for mesh in self.meshes:
            mujoco.mjr_uploadMesh(model,renderer._mjr_context,mesh)
        self.simplified = simplified
