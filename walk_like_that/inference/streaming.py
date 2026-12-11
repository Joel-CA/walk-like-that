"""Causal live rollout: generate ahead, commit only the frame being displayed."""
import torch
from ..data.motion_repr import heading, transform_motion, yaw_matrix
from .rollout import blend, command_trajectory
from .velocity_correction import VelocityCorrection


class StreamingRollout:
    """Style-only changes apply at the next nominal call; commands may trigger early.

    Inputs to step describe the current frame, never future user actions. A command
    change can trigger after F//2 committed frames; otherwise calls occur at F-K.
    Unshown predictions are retained only as the K-frame overlap on replanning.
    """
    def __init__(self, model, diffusion, seed, style_weight=2., past_weight=-1.):
        self.model, self.diffusion, self.seed = model.eval(), diffusion, seed.clone()
        self.style_weight, self.past_weight = style_weight, past_weight
        self.state = {}
        self.reset()

    def reset(self):
        c, layout = self.model.config, self.model.layout
        self.state.clear()
        self.state.update(world=self.seed[-c.past_frames:].clone(), pending=self.seed[:0],
            controller=VelocityCorrection(self.seed[-1,:2], heading(layout.split(self.seed[-1])[1]),
                                          c.future_frames,c.past_frames,c.fps),
            frame_offset=0, unbounded_position=self.seed[-1,:2].clone(),
            unbounded_yaw=heading(layout.split(self.seed[-1])[1]).clone())
        self.prediction = None
        self.consumed = 0
        self.active_command = None
        self.active_tag = None
        self.call_starts = []
        self.generated_this_step = False

    @torch.no_grad()
    def step(self, command, latent, tag=None):
        c, layout, state = self.model.config, self.model.layout, self.state
        changed = self.active_command is not None and not torch.equal(command,self.active_command)
        generate = (self.prediction is None or self.consumed >= c.future_frames-c.overlap
                    or (changed and self.consumed >= c.future_frames//2))
        self.generated_this_step = generate
        if generate:
            current=state['world'][-1]
            yaw=heading(layout.split(current)[1]); origin=current[:3].clone();origin[2]=0
            past=transform_motion(state['world'],layout,origin,yaw,inverse=True)
            controller=state['controller']
            if not controller.errors:controller.observe(current[:2],yaw)
            future=command.repeat(c.future_frames,1)
            adjusted=controller.correct(future[0],current[:2],yaw)
            future += adjusted-future[0].clone()
            trajectory=command_trajectory(future,c.fps)
            generated=self.diffusion.sample(self.model,past[None],trajectory[None],latent,
                                             self.style_weight,self.past_weight)[0]
            generated=transform_motion(generated,layout,origin,yaw)
            self.prediction=blend(state['pending'],generated,layout)
            self.consumed=0
            self.active_command=command.clone()
            self.active_tag=tag
            self.call_starts.append(state['frame_offset'])
        frame=self.prediction[self.consumed].clone()
        self.consumed += 1
        state['world']=torch.cat((state['world'],frame[None]))[-c.past_frames:]
        state['pending']=self.prediction[self.consumed:self.consumed+c.overlap].clone()
        state['controller'].integrate(command)
        state['controller'].observe(frame[:2],heading(layout.split(frame)[1]))
        state['unbounded_position'] += yaw_matrix(state['unbounded_yaw'])[:2,:2]@command[:2]/c.fps
        state['unbounded_yaw'] += command[2]/c.fps
        state['frame_offset'] += 1
        return frame
