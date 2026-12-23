from pathlib import Path
s=Path('train_final.py').read_text().replace("Path('finalrun')","Path('action_only')").replace('tests()','')
s=s[:s.index('    m=nnx.merge')]+'''    def loss(q):
        return nnx.merge(g,q,language,f).compute_loss(key,o,a,train=True).mean()
    l,gr=jax.value_and_grad(loss)(p)
    return l,gr,jnp.zeros(1)
'''+s[s.index('@jax.jit\ndef update'):]
s=s.replace("        tmp=dest","        assert f'SAVED {step} {digest.hexdigest()}' in Path('finalrun/train.log').read_text()\n        tmp=dest")
Path('action_only_train.py').write_text(s)
v=Path('final_main.py').read_text().replace('ev.precheck()',"""ev.root=ev.Path('action_only')
ev.precheck()""")
Path('action_only_eval.py').write_text(v)
Path('action_only_verify.py').write_text(Path('verify_final.py').read_text().replace("Path('finalrun')","Path('action_only')"))
