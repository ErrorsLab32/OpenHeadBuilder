"""Original procedural neutral surface, in metres. X right, Y back, Z up."""

import numpy as np


def neutral(rows=64, cols=96):
    t, a = np.meshgrid(np.linspace(-np.pi/2, np.pi/2, rows+1)[1:-1],
                       np.arange(cols)*2*np.pi/cols, indexing="ij")
    z = 0.118*np.sin(t)
    width = np.interp(z, [-.118,-.09,-.045,0,.065,.118], [.058,.078,.073,.080,.086,.08])
    x = width*np.cos(t)*np.sin(a)
    c = np.cos(a)
    y = -.097*np.cos(t)*c + .010 + .012*(1-c)/2
    # Flatten the face plane and articulate the brow, sockets, nose, lips and chin.
    def g(cx, cz, sx, sz):
        return np.exp(-((abs(x)-cx)/sx)**2-((z-cz)/sz)**2)
    relief = (.009*g(.04,-.015,.026,.057) + .008*g(.030,.021,.029,.010)
              - .009*g(.031,.004,.016,.009) + .014*g(0,.000,.010,.030)
              + .024*g(0,-.021,.013,.012) + .009*g(.013,-.024,.007,.006)
              + .013*g(0,-.052,.032,.027) + .005*g(.006,-.047,.017,.004)
              + .005*g(0,-.056,.022,.005) - .003*g(0,-.051,.022,.0025)
              + .024*g(0,-.089,.032,.025) + .006*g(.043,-.021,.018,.016))
    y -= relief*np.clip(2*c, 0, 1)
    ear = np.exp(-((y-.009)/.014)**2-((z+.014)/.030)**2)
    x += np.sign(x)*(.017*ear - .008*ear**5)
    v = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    n = len(v)
    v = np.vstack((v, [0,.013,-.118], [0,.013,.118]))
    faces = []
    for i in range(n):
        j = i-i%cols+(i+1)%cols
        if i < cols:
            faces.append((n,j,i))
        if i+cols < n:
            faces.extend(((i,j,j+cols), (i,j+cols,i+cols)))
        else:
            faces.append((i,j,n+1))
    return v, np.asarray(faces, dtype=int)


def basis(v):
    """Fixed smooth modes, followed by unilateral difference modes."""
    x,y,z = v.T
    front = np.clip(-y/.045,0,1)
    def g(cx,cz,sx,sz):
        return np.exp(-((abs(x)-cx)/sx)**2-((z-cz)/sz)**2)*front
    def field(w, axis):
        return w[:,None]*np.eye(3)[axis]*.006
    side = np.tanh(x/.02)
    eye = g(.031,.004,.02,.014)
    jaw = np.exp(-((z+.075)/.031)**2)
    lip = g(0,-.052,.027,.014)
    cheek = g(.045,-.022,.026,.024)
    nose = g(0,-.018,.016,.022)
    return np.stack([
        field(nose,1), field(nose,2), field(nose*x/.012,0),
        field(eye*side,0), field(eye,1), field(eye,2),
        field(lip,1), field(lip*x/.022,0), field(lip,2),
        field(jaw*side,0), field(g(0,-.09,.035,.025),1),
        field(cheek,1), field(cheek*side,0), field(g(0,.05,.07,.029),1),
        field(x/.08*np.clip((z+.04)/.08,0,1),0),
        field(np.clip(y/.10,0,1),1), field(x/.08*jaw,1),
        field(eye*side,2), field(lip*side,2), field(nose,0),
        field(cheek*side,1)], axis=2)


ASYMMETRIC = 5


def deform(base, modes, weights):
    return base + modes @ weights


def load_obj(path):
    vertices, faces = [], []
    with open(path, encoding="utf-8-sig") as src:
        for line in src:
            parts = line.partition("#")[0].split()
            if parts[:1] == ["v"]:
                vertices.append(list(map(float, parts[1:4])))
            if parts[:1] == ["f"]:
                idx = [int(p.split("/")[0]) for p in parts[1:]]
                idx = [i-1 if i>0 else len(vertices)+i for i in idx]
                faces.extend((idx[0],a,b) for a,b in zip(idx[1:],idx[2:]))
    v, f = np.asarray(vertices), np.asarray(faces, dtype=int)
    validate(v,f)
    return v,f


def validate(v,f):
    if (v.ndim != 2 or v.shape[1]!=3 or not np.isfinite(v).all()
            or f.ndim!=2 or f.shape[1]!=3 or f.min()<0 or f.max()>=len(v)):
        raise ValueError("Invalid vertices or triangles")
    a,b,c = v[f].transpose(1,0,2)
    normals = np.cross(b-a,c-a)
    if np.min(np.linalg.norm(normals,axis=1)) < 1e-12:
        raise ValueError("Degenerate triangle")
    edges = np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    if len(np.unique(edges,axis=0))!=len(edges):
        raise ValueError("Inconsistent winding or non-manifold edge")
    if np.sum(a*normals)<=0:
        raise ValueError("Check outward normals and origin")


def save_obj(path,v,f):
    validate(v,f)
    with open(path,"w",encoding="ascii") as out:
        out.write("# OpenHeadBuilder, metres, Z up\n")
        np.savetxt(out,v,fmt="v %.9f %.9f %.9f")
        np.savetxt(out,f+1,fmt="f %d %d %d")
