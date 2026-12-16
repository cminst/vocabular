"""Verify exact checkpoint identity, Adam/cosine counters and terminal rows."""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from experiments.qwen_merge_distill import digest,save_torch,write_json
from experiments.qwen_phrase_loss_sweep import learning_rate
from experiments.qwen_phrase_resume import validate_checkpoint


class NativePhraseResume(unittest.TestCase):
    def fixture(self,directory):
        row=torch.nn.Parameter(torch.randn(1,2048))
        optimizer=torch.optim.AdamW([row],lr=learning_rate(1),weight_decay=0.)
        trajectory=[row.detach()[0].clone()]
        for step in [1,2]:
            optimizer.zero_grad();optimizer.param_groups[0]['lr']=learning_rate(step)
            row.square().mean().backward();optimizer.step();trajectory.append(row.detach()[0].clone())
        write_json(directory/'config.json',dict(steps=1000,trainable_values=2048))
        identity=digest(directory/'config.json')
        saved=dict(step=2,row=row.detach(),trajectory=torch.stack(trajectory),optimizer=optimizer.state_dict(),config_sha256=identity)
        save_torch(directory/'checkpoint.pt',saved);save_torch(directory/'vector.pt',dict(row_fp32=row.detach()))
        write_json(directory/'results.json',dict(updates=2,completed=False,config_sha256=identity,vector_sha256=digest(directory/'vector.pt')))
        return saved

    def test_real_Adam_continuation_keeps_counter_and_cosine_horizon(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp);self.fixture(directory)
            native,old=validate_checkpoint(directory)
            self.assertEqual(native['step'],2);self.assertEqual(old['updates'],2)
            row=torch.nn.Parameter(torch.zeros(1,2048));row.data.copy_(native['row'])
            optimizer=torch.optim.AdamW([row]);optimizer.load_state_dict(native['optimizer'])
            self.assertEqual(int(next(iter(optimizer.state.values()))['step']),2)
            optimizer.param_groups[0]['lr']=learning_rate(3)
            row.square().mean().backward();optimizer.step()
            self.assertEqual(int(next(iter(optimizer.state.values()))['step']),3)

    def test_mismatching_Adam_counter_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp);native=self.fixture(directory)
            next(iter(native['optimizer']['state'].values()))['step'].fill_(1)
            save_torch(directory/'checkpoint.pt',native)
            with self.assertRaisesRegex(ValueError,'Adam counter'):validate_checkpoint(directory)

    def test_terminal_row_must_equal_native_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp);native=self.fixture(directory)
            native['row']=native['row']+1;native['trajectory'][-1]=native['row'][0]
            save_torch(directory/'checkpoint.pt',native)
            with self.assertRaisesRegex(ValueError,'exported and native'):validate_checkpoint(directory)


if __name__=='__main__':unittest.main()
