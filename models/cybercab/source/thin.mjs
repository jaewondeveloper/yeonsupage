// thin out hidden and small parts; painted panels, glass and trim edges stay exactly as built
import {NodeIO} from '@gltf-transform/core'; import {ALL_EXTENSIONS} from '@gltf-transform/extensions'; import {weld, simplifyPrimitive, prune} from '@gltf-transform/functions'; import {MeshoptSimplifier} from 'meshoptimizer';
const [,, a, b, ratio='.4'] = process.argv; const io = new NodeIO().registerExtensions(ALL_EXTENSIONS); const d = await io.read(a); await d.transform(weld()); await MeshoptSimplifier.ready;
const keep = new Set(['paint','glass','glass_dark','gloss_black','pillar','lamp_glass']); let n0=0,n1=0;
for (const m of d.getRoot().listMeshes()) for (const p of m.listPrimitives()) { const c = p.getIndices().getCount()/3; n0+=c; if (!keep.has(p.getMaterial().getName()) && c>300) simplifyPrimitive(p,{simplifier:MeshoptSimplifier,ratio:+ratio,error:.0001,lockBorder:false}); n1+=p.getIndices().getCount()/3 }
await d.transform(prune()); await io.write(b,d); console.log('triangles',n0,'->',n1);
