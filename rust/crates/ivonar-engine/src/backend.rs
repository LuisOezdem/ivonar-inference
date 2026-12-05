use anyhow::Result;
use ivonar_cpu::CpuModel;
use ivonar_cuda::CudaModel;
use ivonar_model::config::Config;

pub enum Model {
    Cpu(CpuModel),
    Cuda(CudaModel),
}

pub enum Session {
    Cpu(ivonar_cpu::Session),
    Cuda(ivonar_cuda::CudaSession),
}

pub struct Step {
    pub hidden: Vec<f32>,
    pub logits: Vec<Vec<f32>>,
}

impl Session {
    pub fn try_clone(&self) -> Option<Session> {
        match self {
            Session::Cpu(session) => Some(Session::Cpu(session.clone())),
            Session::Cuda(_) => None,
        }
    }

    pub fn position(&self) -> Option<usize> {
        match self {
            Session::Cpu(session) => Some(session.position),
            Session::Cuda(_) => None,
        }
    }

    pub fn draft_position(&self) -> Option<usize> {
        match self {
            Session::Cpu(session) => Some(session.draft_position),
            Session::Cuda(_) => None,
        }
    }

    pub fn keep_second(&mut self) {
        if let Session::Cpu(session) = self {
            session.drop_mid();
        }
    }
}

impl Model {
    pub fn config(&self) -> &Config {
        match self {
            Model::Cpu(model) => &model.config,
            Model::Cuda(model) => model.config(),
        }
    }

    pub fn device(&self) -> &'static str {
        match self {
            Model::Cpu(_) => "cpu",
            Model::Cuda(_) => "cuda",
        }
    }

    pub fn backend(&self) -> String {
        match self {
            Model::Cpu(model) => format!("ternary ({:?})", model.kernel).to_lowercase(),
            Model::Cuda(_) => "ternary".to_string(),
        }
    }

    pub fn cache_mode(&self) -> String {
        match self {
            Model::Cpu(_) => "latent".to_string(),
            Model::Cuda(model) => model.cache_mode().to_string(),
        }
    }

    pub fn graph(&self) -> bool {
        matches!(self, Model::Cuda(_))
    }

    pub fn session(&self) -> Result<Session> {
        Ok(match self {
            Model::Cpu(model) => Session::Cpu(model.session()),
            Model::Cuda(model) => Session::Cuda(model.session()?),
        })
    }

    pub fn forward(&self, session: &mut Session, tokens: &[u32], all_logits: bool) -> Result<Step> {
        match (self, session) {
            (Model::Cpu(model), Session::Cpu(session)) => {
                let out = model.forward(session, tokens, all_logits, false);
                Ok(Step { hidden: out.hidden, logits: out.logits })
            }
            (Model::Cuda(model), Session::Cuda(session)) => {
                let out = model.forward(session, tokens, all_logits)?;
                Ok(Step { hidden: out.hidden, logits: out.logits })
            }
            _ => anyhow::bail!("session does not belong to this model"),
        }
    }

    pub fn host_draft(&self) -> bool {
        match self {
            Model::Cpu(model) => model.has_draft(),
            Model::Cuda(_) => false,
        }
    }

    pub fn forward_pair(&self, session: &mut Session, first: u32, second: u32) -> Result<Step> {
        match (self, session) {
            (Model::Cpu(model), Session::Cpu(session)) => {
                let out = model.forward(session, &[first, second], true, true);
                Ok(Step { hidden: out.hidden, logits: out.logits })
            }
            _ => anyhow::bail!("paired decoding runs on the CPU backend only"),
        }
    }

    pub fn draft(&self, session: &mut Session, hidden_states: &[f32], next_tokens: &[u32]) -> Result<Vec<f32>> {
        match (self, session) {
            (Model::Cpu(model), Session::Cpu(session)) => model.draft(session, hidden_states, next_tokens),
            _ => anyhow::bail!("the draft head runs on the CPU backend only"),
        }
    }

    pub fn undo_second(&self, session: &mut Session, position: usize) -> Result<()> {
        match (self, session) {
            (Model::Cpu(model), Session::Cpu(session)) => {
                let config = &model.config;
                session.rollback_to_mid(position, config.latent_dim, config.rope_keys * config.rope_dim());
                Ok(())
            }
            _ => anyhow::bail!("paired decoding runs on the CPU backend only"),
        }
    }
}
