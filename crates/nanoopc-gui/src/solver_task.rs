use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};

use nanoopc_core::layout_io::LoadedLayoutClip;
use nanoopc_core::optics::OpticalParams;
use nanoopc_core::solvers::{IterationRecord, RunResult, SolverConfig, run_solver_with_progress};

pub(crate) enum SolverEvent {
    Progress(IterationRecord, usize),
    Finished(Box<RunResult>),
    Failed(String),
    Discarded,
}

/// Owns one background solve. A solve for a replaced clip stays busy until
/// the worker exits, but its progress and result no longer reach the view.
pub(crate) struct SolverTask {
    events: Receiver<SolverEvent>,
    cancelled: Arc<AtomicBool>,
    discard_result: bool,
}

impl SolverTask {
    pub(crate) fn start(
        ctx: egui::Context,
        clip: &LoadedLayoutClip,
        optical: OpticalParams,
        config: SolverConfig,
    ) -> io::Result<Self> {
        let polygons = clip.target_polygons.clone();
        let roi = Some(clip.roi_nm);
        let (sender, events) = mpsc::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker_cancelled = Arc::clone(&cancelled);

        std::thread::Builder::new()
            .name("nanoopc-solver".into())
            .spawn(move || {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    run_solver_with_progress(&polygons, &optical, &config, roi, |record, total| {
                        let sent = sender
                            .send(SolverEvent::Progress(record.clone(), total))
                            .is_ok();
                        ctx.request_repaint();
                        sent && !worker_cancelled.load(Ordering::Relaxed)
                    })
                }));
                let event = match result {
                    Ok(Ok(result)) => SolverEvent::Finished(Box::new(result)),
                    Ok(Err(err)) => SolverEvent::Failed(err.to_string()),
                    Err(_) => SolverEvent::Failed("background solver panicked".into()),
                };
                let _ = sender.send(event);
                ctx.request_repaint();
            })?;

        Ok(Self {
            events,
            cancelled,
            discard_result: false,
        })
    }

    pub(crate) fn can_cancel(&self) -> bool {
        !self.cancelled.load(Ordering::Relaxed)
    }

    pub(crate) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    pub(crate) fn discard(&mut self) {
        self.discard_result = true;
        self.cancel();
    }

    pub(crate) fn poll(&self) -> Option<SolverEvent> {
        loop {
            match self.events.try_recv() {
                Ok(SolverEvent::Progress(..)) if self.discard_result => continue,
                Err(TryRecvError::Empty) => return None,
                _ if self.discard_result => return Some(SolverEvent::Discarded),
                Ok(event) => return Some(event),
                Err(TryRecvError::Disconnected) => {
                    return Some(SolverEvent::Failed("background solver disconnected".into()));
                }
            }
        }
    }
}
