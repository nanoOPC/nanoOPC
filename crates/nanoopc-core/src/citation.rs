use serde::{Deserialize, Serialize};

/// Structured academic publication reference for optical models, metrics, and OPC/ILT solvers.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PaperCitation {
    pub key: String,
    pub authors: String,
    pub title: String,
    pub venue: String,
    pub year: u16,
    pub pages: Option<String>,
    pub doi: Option<String>,
    pub url: Option<String>,
    pub bibtex: String,
    pub role: String,
}

impl PaperCitation {
    /// Format the citation in standard IEEE reference style.
    pub fn to_ieee(&self) -> String {
        let mut s = format!("{}, \"{},\" {}", self.authors, self.title, self.venue);
        if let Some(pages) = &self.pages {
            s.push_str(&format!(", pp. {pages}"));
        }
        s.push_str(&format!(", {}.", self.year));
        if let Some(doi) = &self.doi {
            s.push_str(&format!(" DOI: {doi}."));
        }
        s
    }
}

/// Literature cited by solver metadata and `nanoopc citations`.
/// The project reference index also documents software, datasets, and background sources.
pub fn all_citations() -> Vec<PaperCitation> {
    vec![
        PaperCitation {
            key: "hopkins1953".into(),
            authors: "H. H. Hopkins".into(),
            title: "On the diffraction theory of optical images".into(),
            venue: "Proceedings of the Royal Society of London. Series A. Mathematical and Physical Sciences, vol. 217, no. 1130".into(),
            year: 1953,
            pages: Some("408-432".into()),
            doi: Some("10.1098/rspa.1953.0071".into()),
            url: Some("https://doi.org/10.1098/rspa.1953.0071".into()),
            bibtex: "@article{hopkins1953,\n  author  = {Hopkins, H. H.},\n  title   = {On the diffraction theory of optical images},\n  journal = {Proceedings of the Royal Society of London. Series A},\n  volume  = {217},\n  number  = {1130},\n  pages   = {408--432},\n  year    = {1953},\n  doi     = {10.1098/rspa.1953.0071}\n}".into(),
            role: "Partially coherent imaging equation and Transmission Cross-Coefficient (TCC) formulation".into(),
        },
        PaperCitation {
            key: "pati1994socs".into(),
            authors: "Y. C. Pati and T. Kailath".into(),
            title: "Phase-shifting masks for microlithography: automated design and mask requirements".into(),
            venue: "Journal of the Optical Society of America A, vol. 11, no. 9".into(),
            year: 1994,
            pages: Some("2438-2452".into()),
            doi: Some("10.1364/JOSAA.11.002438".into()),
            url: Some("https://doi.org/10.1364/JOSAA.11.002438".into()),
            bibtex: "@article{pati1994socs,\n  author  = {Pati, Y. C. and Kailath, T.},\n  title   = {Phase-shifting masks for microlithography: automated design and mask requirements},\n  journal = {Journal of the Optical Society of America A},\n  volume  = {11},\n  number  = {9},\n  pages   = {2438--2452},\n  year    = {1994},\n  doi     = {10.1364/JOSAA.11.002438}\n}".into(),
            role: "Eigen-decomposition of Hopkins TCC into Sum-of-Coherent-Systems (SOCS) kernels".into(),
        },
        PaperCitation {
            key: "cobb1995fast".into(),
            authors: "N. B. Cobb and A. Zakhor".into(),
            title: "Fast, low-complexity mask design".into(),
            venue: "Proceedings of SPIE, vol. 2440, Optical/Laser Microlithography VIII".into(),
            year: 1995,
            pages: Some("313-327".into()),
            doi: Some("10.1117/12.209263".into()),
            url: Some("https://doi.org/10.1117/12.209263".into()),
            bibtex: "@inproceedings{cobb1995fast,\n  author    = {Cobb, Nicolas B. and Zakhor, Avideh},\n  title     = {Fast, low-complexity mask design},\n  booktitle = {Proceedings of SPIE, Optical/Laser Microlithography VIII},\n  volume    = {2440},\n  pages     = {313--327},\n  year      = {1995},\n  doi       = {10.1117/12.209263}\n}".into(),
            role: "Rule-based biasing, line-end/corner serif heuristics, and fast OPC foundations".into(),
        },
        PaperCitation {
            key: "cobb1996socs".into(),
            authors: "N. B. Cobb, A. Zakhor, and E. A. Miloslavsky".into(),
            title: "Mathematical and CAD framework for proximity correction".into(),
            venue: "Proceedings of SPIE, vol. 2726, Optical Microlithography IX".into(),
            year: 1996,
            pages: Some("208-222".into()),
            doi: Some("10.1117/12.240907".into()),
            url: Some("https://doi.org/10.1117/12.240907".into()),
            bibtex: "@inproceedings{cobb1996socs,\n  author    = {Cobb, Nicolas B. and Zakhor, Avideh and Miloslavsky, Eugene A.},\n  title     = {Mathematical and CAD framework for proximity correction},\n  booktitle = {Proceedings of SPIE, Optical Microlithography IX},\n  volume    = {2726},\n  pages     = {208--222},\n  year      = {1996},\n  doi       = {10.1117/12.240907}\n}".into(),
            role: "Edge segmentation, SOCS imaging CAD framework, and iterative EPE-driven MBOPC".into(),
        },
        PaperCitation {
            key: "cobb1997vtr".into(),
            authors: "N. B. Cobb, A. Zakhor, M. Reihani, F. Jahansooz, and V. N. V. Raghavan".into(),
            title: "Experimental results on optical proximity correction with variable-threshold resist model".into(),
            venue: "Proceedings of SPIE, vol. 3051, Optical Microlithography X".into(),
            year: 1997,
            pages: Some("458-468".into()),
            doi: Some("10.1117/12.275977".into()),
            url: Some("https://doi.org/10.1117/12.275977".into()),
            bibtex: "@inproceedings{cobb1997vtr,\n  author    = {Cobb, Nicolas B. and Zakhor, Avideh and Reihani, Mehran and Jahansooz, Farvardin and Raghavan, Vijaya N. V.},\n  title     = {Experimental results on optical proximity correction with variable-threshold resist model},\n  booktitle = {Proceedings of SPIE, Optical Microlithography X},\n  volume    = {3051},\n  pages     = {458--468},\n  year      = {1997},\n  doi       = {10.1117/12.275977}\n}".into(),
            role: "Variable-Threshold Resist (VTR) modeling and experimental MBOPC validation".into(),
        },
        PaperCitation {
            key: "cobb1998thesis".into(),
            authors: "N. B. Cobb".into(),
            title: "Fast Optical and Process Proximity Correction Algorithms for Integrated Circuit Manufacturing".into(),
            venue: "Ph.D. Dissertation, Department of Electrical Engineering and Computer Sciences, University of California at Berkeley".into(),
            year: 1998,
            pages: None,
            doi: None,
            url: Some("https://www2.eecs.berkeley.edu/Pubs/TechRpts/1998/8059.html".into()),
            bibtex: "@phdthesis{cobb1998thesis,\n  author = {Cobb, Nicolas Bailey},\n  title  = {Fast Optical and Process Proximity Correction Algorithms for Integrated Circuit Manufacturing},\n  school = {University of California, Berkeley},\n  year   = {1998},\n  url    = {https://www2.eecs.berkeley.edu/Pubs/TechRpts/1998/8059.html}\n}".into(),
            role: "Comprehensive mathematical formulation of edge fragmentation, EPE feedback, and SOCS MBOPC".into(),
        },
        PaperCitation {
            key: "poonawala2007ilt".into(),
            authors: "A. Poonawala and P. Milanfar".into(),
            title: "Mask Design for Optical Microlithography—An Inverse Imaging Problem".into(),
            venue: "IEEE Transactions on Image Processing, vol. 16, no. 3".into(),
            year: 2007,
            pages: Some("774-788".into()),
            doi: Some("10.1109/TIP.2006.891332".into()),
            url: Some("https://doi.org/10.1109/TIP.2006.891332".into()),
            bibtex: "@article{poonawala2007ilt,\n  author  = {Poonawala, Amyn and Milanfar, Peyman},\n  title   = {Mask Design for Optical Microlithography---An Inverse Imaging Problem},\n  journal = {IEEE Transactions on Image Processing},\n  volume  = {16},\n  number  = {3},\n  pages   = {774--788},\n  year    = {2007},\n  doi     = {10.1109/TIP.2006.891332}\n}".into(),
            role: "Continuous sigmoid-relaxed pixel-based Inverse Lithography Technology (ILT) with TV and binarization regularization".into(),
        },
        PaperCitation {
            key: "yu2007intensity".into(),
            authors: "P. Yu and D. Z. Pan".into(),
            title: "A Novel Intensity based Optical Proximity Correction Algorithm with Speedup in Lithography Simulation".into(),
            venue: "Proceedings of the 2007 IEEE/ACM International Conference on Computer-Aided Design (ICCAD)".into(),
            year: 2007,
            pages: Some("854-859".into()),
            doi: Some("10.1109/ICCAD.2007.4397371".into()),
            url: Some("https://doi.org/10.1109/ICCAD.2007.4397371".into()),
            bibtex: "@inproceedings{yu2007intensity,\n  author    = {Yu, Peng and Pan, David Z.},\n  title     = {A Novel Intensity based Optical Proximity Correction Algorithm with Speedup in Lithography Simulation},\n  booktitle = {Proceedings of the IEEE/ACM International Conference on Computer-Aided Design (ICCAD)},\n  pages     = {854--859},\n  year      = {2007},\n  doi       = {10.1109/ICCAD.2007.4397371}\n}".into(),
            role: "Intensity-error and intensity-slope driven edge movement at Model Evaluation Points".into(),
        },
        PaperCitation {
            key: "shen2009levelset".into(),
            authors: "Y. Shen, N. Wong, and E. Y. Lam".into(),
            title: "Level-set-based inverse lithography for photomask synthesis".into(),
            venue: "Optics Express, vol. 17, no. 26".into(),
            year: 2009,
            pages: Some("23690-23701".into()),
            doi: Some("10.1364/OE.17.023690".into()),
            url: Some("https://doi.org/10.1364/OE.17.023690".into()),
            bibtex: "@article{shen2009levelset,\n  author  = {Shen, Yijiang and Wong, Ngai and Lam, Edmund Y.},\n  title   = {Level-set-based inverse lithography for photomask synthesis},\n  journal = {Optics Express},\n  volume  = {17},\n  number  = {26},\n  pages   = {23690--23701},\n  year    = {2009},\n  doi     = {10.1364/OE.17.023690}\n}".into(),
            role: "Signed-distance level-set representation and gradient flow for curvilinear photomask synthesis".into(),
        },
        PaperCitation {
            key: "shen2011robust_levelset".into(),
            authors: "Y. Shen, N. Jia, N. Wong, and E. Y. Lam".into(),
            title: "Robust level-set-based inverse lithography".into(),
            venue: "Optics Express, vol. 19, no. 6".into(),
            year: 2011,
            pages: Some("5511-5521".into()),
            doi: Some("10.1364/OE.19.005511".into()),
            url: Some("https://doi.org/10.1364/OE.19.005511".into()),
            bibtex: "@article{shen2011robust_levelset,\n  author  = {Shen, Yijiang and Jia, Ningning and Wong, Ngai and Lam, Edmund Y.},\n  title   = {Robust level-set-based inverse lithography},\n  journal = {Optics Express},\n  volume  = {19},\n  number  = {6},\n  pages   = {5511--5521},\n  year    = {2011},\n  doi     = {10.1364/OE.19.005511}\n}".into(),
            role: "Process-variation robustness and curvature regularization in level-set ILT".into(),
        },
        PaperCitation {
            key: "banerjee2013iccad".into(),
            authors: "S. Banerjee, Z. Li, and S. R. Nassif".into(),
            title: "ICCAD-2013 CAD contest in mask optimization and benchmark suite".into(),
            venue: "Proceedings of the 2013 IEEE/ACM International Conference on Computer-Aided Design (ICCAD)".into(),
            year: 2013,
            pages: Some("271-274".into()),
            doi: Some("10.1109/ICCAD.2013.6691131".into()),
            url: Some("https://doi.org/10.1109/ICCAD.2013.6691131".into()),
            bibtex: "@inproceedings{banerjee2013iccad,\n  author    = {Banerjee, Shayak and Li, Zhuo and Nassif, Sani R.},\n  title     = {ICCAD-2013 CAD contest in mask optimization and benchmark suite},\n  booktitle = {Proceedings of the IEEE/ACM International Conference on Computer-Aided Design (ICCAD)},\n  pages     = {271--274},\n  year      = {2013},\n  doi       = {10.1109/ICCAD.2013.6691131}\n}".into(),
            role: "Standardized mask optimization evaluation metrics: L2 pattern error, PVBand, and EPE violations".into(),
        },
        PaperCitation {
            key: "gao2014mosaic".into(),
            authors: "J.-R. Gao, X. Xu, B. Yu, and D. Z. Pan".into(),
            title: "MOSAIC: Mask Optimizing Solution With Process Window Aware Inverse Correction".into(),
            venue: "Proceedings of the 51st Annual Design Automation Conference (DAC)".into(),
            year: 2014,
            pages: Some("1-6".into()),
            doi: Some("10.1145/2593069.2593163".into()),
            url: Some("https://doi.org/10.1145/2593069.2593163".into()),
            bibtex: "@inproceedings{gao2014mosaic,\n  author    = {Gao, Jhih-Rong and Xu, Xiaoqing and Yu, Bei and Pan, David Z.},\n  title     = {MOSAIC: Mask Optimizing Solution With Process Window Aware Inverse Correction},\n  booktitle = {Proceedings of the 51st Annual Design Automation Conference (DAC)},\n  pages     = {1--6},\n  year      = {2014},\n  doi       = {10.1145/2593069.2593163}\n}".into(),
            role: "Process-window-aware multi-corner ILT jointly minimizing nominal error and PVBand".into(),
        },
        PaperCitation {
            key: "zheng2023openilt".into(),
            authors: "S. Zheng, B. Yu, and M. D. F. Wong".into(),
            title: "OpenILT: An Open Source Inverse Lithography Technique Framework (Invited Paper)".into(),
            venue: "Proceedings of the 2023 IEEE 15th International Conference on ASIC (ASICON)".into(),
            year: 2023,
            pages: Some("1-4".into()),
            doi: Some("10.1109/ASICON58565.2023.10396314".into()),
            url: Some("https://doi.org/10.1109/ASICON58565.2023.10396314".into()),
            bibtex: "@inproceedings{zheng2023openilt,\n  author    = {Zheng, Su and Yu, Bei and Wong, Martin D. F.},\n  title     = {OpenILT: An Open Source Inverse Lithography Technique Framework (Invited Paper)},\n  booktitle = {Proceedings of the IEEE 15th International Conference on ASIC (ASICON)},\n  pages     = {1--4},\n  year      = {2023},\n  doi       = {10.1109/ASICON58565.2023.10396314}\n}".into(),
            role: "Modular open-source computational lithography benchmarking architecture reference".into(),
        },
        PaperCitation {
            key: "chen2024diffopc".into(),
            authors: "G. Chen, H. Yang, H. M. Ren, B. Yu, and D. Z. Pan".into(),
            title: "Differentiable Edge-based OPC".into(),
            venue: "Proceedings of the 43rd IEEE/ACM International Conference on Computer-Aided Design (ICCAD)".into(),
            year: 2024,
            pages: Some("1-9".into()),
            doi: Some("10.1145/3676536.3676764".into()),
            url: Some("https://doi.org/10.1145/3676536.3676764".into()),
            bibtex: "@inproceedings{chen2024diffopc,\n  author    = {Chen, Guojin and Yang, Haoyu and Ren, Haoxing Mark and Yu, Bei and Pan, David Z.},\n  title     = {Differentiable Edge-based OPC},\n  booktitle = {Proceedings of the 43rd IEEE/ACM International Conference on Computer-Aided Design (ICCAD)},\n  year      = {2024},\n  doi       = {10.1145/3676536.3676764}\n}".into(),
            role: "Midpoint-anchored fragmentation used by the diff_opc segmentation strategy".into(),
        },
        PaperCitation {
            key: "trouiller2006opc".into(),
            authors: "Y. Trouiller".into(),
            title: "From 120 to 32 nm CMOS technology: development of OPC and RET to rescue optical lithography".into(),
            venue: "Comptes Rendus Physique, vol. 7".into(),
            year: 2006,
            pages: Some("887-895".into()),
            doi: Some("10.1016/j.crhy.2006.10.001".into()),
            url: Some("https://doi.org/10.1016/j.crhy.2006.10.001".into()),
            bibtex: "@article{trouiller2006opc,\n  author  = {Trouiller, Yorick},\n  title   = {From 120 to 32 nm {CMOS} technology: development of {OPC} and {RET} to rescue optical lithography},\n  journal = {Comptes Rendus Physique},\n  volume  = {7},\n  pages   = {887--895},\n  year    = {2006},\n  doi     = {10.1016/j.crhy.2006.10.001}\n}".into(),
            role: "Edge fragmentation and simulation site placement in model-based OPC".into(),
        },
        PaperCitation {
            key: "bahnas2006adaptive_sites".into(),
            authors: "M. Bahnas, M. Al-Imam, A. Seoud, P. LaCour, and H. F. Ragai".into(),
            title: "Implementation of adaptive site optimization in model-based OPC for minimizing ripples".into(),
            venue: "Proceedings of SPIE, vol. 6156, art. 615615".into(),
            year: 2006,
            pages: None,
            doi: Some("10.1117/12.660180".into()),
            url: Some("https://doi.org/10.1117/12.660180".into()),
            bibtex: "@inproceedings{bahnas2006adaptive_sites,\n  author    = {Bahnas, M. and Al-Imam, M. and Seoud, A. and LaCour, P. and Ragai, H. F.},\n  title     = {Implementation of adaptive site optimization in model-based {OPC} for minimizing ripples},\n  booktitle = {Proceedings of SPIE},\n  volume    = {6156},\n  pages     = {615615},\n  year      = {2006},\n  doi       = {10.1117/12.660180}\n}".into(),
            role: "Aerial-image-based adaptive site placement, a reference for baseline_max_epe".into(),
        },
        PaperCitation {
            key: "liao2022distributedopc".into(),
            authors: "W.-P. Liao et al.".into(),
            title: "I-line photolithographic metalenses enabled by distributed optical proximity correction with a deep-learning model".into(),
            venue: "Optics Express, vol. 30, no. 12".into(),
            year: 2022,
            pages: Some("21184-21194".into()),
            doi: Some("10.1364/OE.456469".into()),
            url: Some("https://doi.org/10.1364/OE.456469".into()),
            bibtex: "@article{liao2022distributedopc,\n  author  = {Liao, Wei-Ping and Liu, Hsueh-Li and Lin, Yu-Fan and Su, Sheng-Siang and Chen, Yu-Teng and Lin, Guan-Bo and Tseng, Tsung-Chieh and Lin, Tong-Ke and Chen, Chun-Chi and Huang, Wen-Hsien and Chen, Shih-Wei and Shieh, Jia-Min and Yu, Peichen and Chang, You-Chia},\n  title   = {I-line photolithographic metalenses enabled by distributed optical proximity correction with a deep-learning model},\n  journal = {Optics Express},\n  volume  = {30},\n  number  = {12},\n  pages   = {21184--21194},\n  year    = {2022},\n  doi     = {10.1364/OE.456469}\n}".into(),
            role: "Overlapping windows for distributed OPC. The DBU ownership and seam verification are nanoOPC project logic.".into(),
        },
        PaperCitation {
            key: "kingma2014adam".into(),
            authors: "D. P. Kingma and J. Ba".into(),
            title: "Adam: A Method for Stochastic Optimization".into(),
            venue: "arXiv:1412.6980".into(),
            year: 2014,
            pages: None,
            doi: Some("10.48550/arXiv.1412.6980".into()),
            url: Some("https://arxiv.org/abs/1412.6980".into()),
            bibtex: "@misc{kingma2014adam,\n  author = {Kingma, Diederik P. and Ba, Jimmy},\n  title  = {Adam: A Method for Stochastic Optimization},\n  year   = {2014},\n  eprint = {1412.6980},\n  archivePrefix = {arXiv},\n  doi    = {10.48550/arXiv.1412.6980},\n  url    = {https://arxiv.org/abs/1412.6980}\n}".into(),
            role: "Adam update for continuous pixel and process-window-aware ILT.".into(),
        },
    ]
}

pub fn citations_by_keys(keys: &[&str]) -> Vec<PaperCitation> {
    let all = all_citations();
    keys.iter()
        .filter_map(|k| all.iter().find(|c| c.key == *k).cloned())
        .collect()
}

pub fn export_bibtex(keys: Option<&[&str]>) -> String {
    let items = match keys {
        Some(k) => citations_by_keys(k),
        None => all_citations(),
    };
    items
        .into_iter()
        .map(|c| c.bibtex)
        .collect::<Vec<_>>()
        .join("\n\n")
}
