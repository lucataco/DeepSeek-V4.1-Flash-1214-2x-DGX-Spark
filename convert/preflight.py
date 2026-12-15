"""Validate EXL3 module allocation without executing a forward pass on the metadata-only fixture."""
import json,gzip,collections,math
from pathlib import Path
from exllamav3.conversion.convert_model import get_base_model,create_q_strategy_from_recipe
from exllamav3.conversion.calibration_data import get_default_calibration
layout=json.load(gzip.open('layout.json.gz'))
expected={k[:-8]:shape[-1]//16 for k,(dtype,shape) in layout.items() if k.endswith('.trellis')}
recipe={k:v for k,v in expected.items() if k.startswith('layers.')}
args=dict(in_dir='input',vision_bits=16,cal_rows=250,cal_cols=2048)
from adapter import install_adapter
install_adapter()
config,model,mtp,vision,tok,state=get_base_model(args)
print('SCHEDULE',[(i,m.key) for i,m in enumerate(model.modules[:12])])
strategy,bpw=create_q_strategy_from_recipe(model,mtp,config,recipe,6,4,half_steps=True)
assert strategy==expected, (list(set(strategy.items())-set(expected.items()))[:15], list(set(expected.items())-set(strategy.items()))[:15])
assert len(strategy)==47900 and len(recipe)==46701 and round(bpw,2)==2.90
for module in model.modules+mtp.modules:
    for m in module:
        if m.key in strategy and hasattr(m,'in_features'):
            assert layout[m.key+'.trellis']==['I16',[m.in_features//16,m.out_features//16,16*strategy[m.key]]],m.key
rows=get_default_calibration(args,tok)
assert len(rows)==args['cal_rows'] and all(tuple(x.shape)==(1,2048) for x in rows)
print('VALIDATED',len(strategy),'linears, bpw',bpw,'calibration',len(rows),'rows')
print('Output bytes',sum(math.prod(s)*dict(I16=2,I32=4,F16=2,BF16=2,F32=4)[d] for d,s in layout.values()))
Path('recipe.yaml').write_text(json.dumps({'target_bpw':2.9,'head_bits':6,'tensors':recipe},indent=1))
