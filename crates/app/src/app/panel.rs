//! The side panel: everything the user can set, and how the solver is doing.

use std::collections::BTreeSet;
use std::sync::Arc;

use teekas_pixel_core::{DistanceLaw, Mode};

use super::{tr, Action, App, BLOCK_COLUMNS};
use crate::blocks;
use crate::facing::Facing;
use crate::images::{Picture, Side};
use crate::minecraft::{self, Card, KindsBy};
use crate::session::{Session, MAX_SIDE};
use crate::sim::{MagnetMode, Physics, RenderMode};
use crate::tiles::{self, GridBy, Order};

/// Hungarian time ≈ this · n³ on real pictures, measured on a laptop CPU with
/// AVX2 (96×96: 167 s headless, 264 s with the window running); about 3x
/// slower without AVX2.
const EXACT_SECS_PER_N3: f64 = 3.0e-10;
/// Above this estimate the exact mode shows a warning.
const EXACT_WARN_SECS: f64 = 20.0;
/// Most kinds the slider offers for a palette chosen to suit B.
const MAX_BEST_KINDS: u32 = 64;
const SWATCHES: [[u8; 3]; 12] = [
    [0, 0, 0],
    [128, 128, 128],
    [255, 255, 255],
    [220, 40, 40],
    [250, 140, 30],
    [250, 215, 60],
    [60, 170, 70],
    [40, 190, 200],
    [40, 90, 220],
    [130, 60, 190],
    [240, 130, 180],
    [130, 80, 45],
];

/// A mob of the palette; the tooltip shows it next to what the matching sees.
fn mob_card(ui: &mut egui::Ui, ru: bool, card: &Card, icon: &egui::TextureHandle) -> egui::Response {
    let whole = egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0));
    let (rect, resp) = ui.allocate_exact_size(egui::Vec2::splat(30.0), egui::Sense::click());
    ui.painter().image(icon.id(), rect, whole, egui::Color32::WHITE);
    if resp.hovered() {
        ui.painter().rect_stroke(rect, 2.0, (2.0, ui.visuals().selection.bg_fill));
    }
    resp.on_hover_ui(|ui| {
        ui.strong(&card.name);
        if card.count > 0 {
            ui.label(format!("{}: {}", tr(ru, "in the crowd", "в толпе"), card.count));
        }
        ui.horizontal(|ui| {
            let side = 96.0;
            let (rect, _) = ui.allocate_exact_size(egui::Vec2::splat(side), egui::Sense::hover());
            ui.painter().image(icon.id(), rect, whole, egui::Color32::WHITE);
            let (rect, _) = ui.allocate_exact_size(egui::Vec2::splat(side), egui::Sense::hover());
            let zones = card.zones.len().isqrt();
            let step = side / zones as f32;
            for (i, c) in card.zones.iter().enumerate() {
                let at = rect.min + egui::vec2((i % zones) as f32, (i / zones) as f32) * step;
                let cell = egui::Rect::from_min_size(at, egui::Vec2::splat(step));
                ui.painter().rect_filled(cell, 0.0, egui::Color32::from_rgb(c[0], c[1], c[2]));
            }
        });
        ui.weak(tr(ru, "right: how the program sees it", "справа: как его видит программа"));
    })
}

/// `dim`: floats per look, which the inner loop walks over.
fn exact_estimate_secs(n: usize, dim: usize) -> f64 {
    #[cfg(target_arch = "x86_64")]
    let simd = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let simd = false;
    let look = (dim as f64 + 4.0) / 7.0;
    EXACT_SECS_PER_N3 * (n as f64).powi(3) * look * if simd { 1.0 } else { 3.0 }
}

impl App {
    pub(super) fn panel(&mut self, ui: &mut egui::Ui, actions: &mut Vec<Action>) {
        let ru = self.c.ru;
        ui.spacing_mut().slider_width = 150.0;
        ui.horizontal(|ui| {
            ui.heading("TeekasPixel");
            ui.add_space(12.0);
            ui.selectable_value(&mut self.c.ru, true, "RU");
            ui.selectable_value(&mut self.c.ru, false, "EN");
        });
        ui.weak(tr(
            ru,
            "Nothing is drawn or erased: the pixels of A only move to build B.",
            "Ничего не рисуется и не стирается: пиксели A только перелетают, собирая B.",
        ));
        ui.add_space(6.0);

        self.pictures_section(ui, actions);
        self.direction_section(ui, actions);
        self.solver_section(ui, actions);
        self.physics_section(ui);
        self.view_section(ui, actions);
        if let Some((msg, error)) = &self.message {
            ui.add_space(6.0);
            let color = if *error {
                egui::Color32::from_rgb(240, 110, 110)
            } else {
                egui::Color32::from_rgb(130, 200, 140)
            };
            ui.colored_label(color, msg);
        }
    }

    /// Which pictures A and B are, and what elements they are made of.
    fn pictures_section(&mut self, ui: &mut egui::Ui, actions: &mut Vec<Action>) {
        let ru = self.c.ru;
        let busy = self.dialog.is_some();
        egui::CollapsingHeader::new(tr(ru, "Pictures", "Картинки"))
            .default_open(true)
            .show(ui, |ui| {
                for (which, label, current) in [
                    (
                        Side::Source,
                        tr(ru, "From (A):", "Из чего (A):"),
                        self.c.source.clone(),
                    ),
                    (
                        Side::Target,
                        tr(ru, "Into (B):", "Во что (B):"),
                        self.c.target.clone(),
                    ),
                ] {
                    ui.horizontal(|ui| {
                        ui.label(label);
                        ui.strong(current.label(ru));
                    });
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .add_enabled(!busy, egui::Button::new(tr(ru, "File…", "Файл…")))
                            .clicked()
                        {
                            actions.push(Action::Pick(which));
                        }
                        if ui
                            .add_enabled(!busy, egui::Button::new(tr(ru, "Video…", "Видео…")))
                            .on_hover_text(match which {
                                Side::Source => tr(
                                    ru,
                                    "The pixels of a playing video build B: their colours change with every frame, and they keep rearranging (needs ffmpeg in PATH)",
                                    "B собирается из пикселей идущего видео: их цвета меняются с каждым кадром, и они всё время перестраиваются (нужен ffmpeg в PATH)",
                                ),
                                Side::Target => tr(
                                    ru,
                                    "Stream a video file frame by frame as a live target (needs ffmpeg in PATH)",
                                    "Потоковое видео как живая цель: пиксели перетекают за кадрами (нужен ffmpeg в PATH)",
                                ),
                            })
                            .clicked()
                        {
                            actions.push(Action::PickVideo(which));
                        }
                        let scanning = self.cameras_rx.is_some();
                        if ui
                            .add_enabled(!scanning, egui::Button::new(tr(ru, "Webcam", "Камера")))
                            .on_hover_text(match which {
                                Side::Source => tr(
                                    ru,
                                    "Build B out of what your webcam sees right now (needs ffmpeg in PATH)",
                                    "Собирать B из того, что прямо сейчас видит вебкамера (нужен ffmpeg в PATH)",
                                ),
                                Side::Target => tr(
                                    ru,
                                    "Capture your webcam as a live target (needs ffmpeg in PATH)",
                                    "Вебкамера как живая цель в реальном времени (нужен ffmpeg в PATH)",
                                ),
                            })
                            .clicked()
                        {
                            actions.push(Action::PickCamera(which));
                        }
                        if scanning && self.pick_camera_when_ready == Some(which) {
                            ui.spinner();
                        }
                        if ui.button(tr(ru, "Gradient", "Градиент")).clicked() {
                            actions.push(Action::Set(which, Picture::Gradient));
                        }
                        if ui.button(tr(ru, "Built-in", "Встроенная")).clicked() {
                            actions.push(Action::Set(which, Picture::Builtin));
                        }
                        let other = match which {
                            Side::Source => &self.c.target,
                            Side::Target => &self.c.source,
                        };
                        if ui
                            .add_enabled(!matches!(other, Picture::Drawing(_)), egui::Button::new(tr(ru, "Drawing", "Рисунок")))
                            .on_hover_text(match which {
                                Side::Source => tr(
                                    ru,
                                    "Paint a picture yourself and watch it slowly turn into B, even while you paint",
                                    "Нарисуй картинку сам и смотри, как она медленно превращается в B, даже пока рисуешь",
                                ),
                                Side::Target => tr(
                                    ru,
                                    "Paint over A with the mouse: its pixels flow into your strokes",
                                    "Рисуй мышкой поверх A: её пиксели перетекают в твои мазки",
                                ),
                            })
                            .on_disabled_hover_text(tr(
                                ru,
                                "Only one of A and B can be the drawing",
                                "Рисунком может быть только одна из картинок, A или B",
                            ))
                            .clicked()
                        {
                            actions.push(Action::Set(which, Picture::Drawing(Arc::default())));
                        }
                        if which == Side::Source
                            && ui
                                .add_enabled(!busy, egui::Button::new(tr(ru, "Folder…", "Папка…")))
                                .on_hover_text(tr(
                                    ru,
                                    "Every picture in the folder becomes a tile that flies into place",
                                    "Каждая картинка из папки становится плиткой, которая летит на своё место",
                                ))
                                .clicked()
                        {
                            actions.push(Action::PickFolder);
                        }
                        if which == Side::Source
                            && ui
                                .add_enabled(!busy, egui::Button::new(tr(ru, "Mobs", "Мобы")))
                                .on_hover_text(tr(
                                    ru,
                                    "Minecraft mobs seen from above, one per block. The run can be exported for the mod.",
                                    "Мобы Minecraft, вид сверху, по одному на блок. Забег можно сохранить для мода.",
                                ))
                                .clicked()
                        {
                            actions.push(Action::PickMobs);
                        }
                    });
                    if which == Side::Source
                        && current.is_still()
                        && ui
                            .checkbox(&mut self.c.tiles.cut, tr(ru, "cut into pieces", "нарезать на кусочки"))
                            .on_hover_text(tr(
                                ru,
                                "Square pieces of A move instead of single pixels, like a puzzle put together wrong",
                                "Двигаются не отдельные пиксели, а квадратные кусочки A, как пазл, собранный не так",
                            ))
                            .changed()
                    {
                        actions.push(Action::Rebuild);
                    }
                    if current.is_live() {
                        self.live_settings(ui, which, actions);
                    }
                }
                if [&self.c.source, &self.c.target].iter().any(|p| matches!(p, Picture::Drawing(_))) {
                    ui.add_space(4.0);
                    self.drawing_settings(ui, actions);
                }
                if self.c.source.is_live() || self.c.target.is_live() {
                    self.live_tip(ui);
                }
                let folder = self.c.source.is_collection();
                let mobs = matches!(self.c.source, Picture::Mobs(_));
                let cut = self.c.tiles.cuts(&self.c.source);
                if mobs {
                    ui.add_space(4.0);
                    self.mob_settings(ui, actions);
                } else if folder {
                    ui.add_space(4.0);
                    self.folder_settings(ui);
                }
                if folder || cut {
                    self.tile_settings(ui, actions);
                }
                ui.add_space(4.0);
                if !folder || mobs || self.c.tiles.grid_by == GridBy::Width {
                    let (width, max) = if cut {
                        (&mut self.c.cut_width, crate::session::MAX_TILE_SIDE)
                    } else if mobs {
                        (&mut self.c.mob_width, minecraft::MAX_SIDE)
                    } else {
                        (&mut self.c.width, if folder { crate::session::MAX_TILE_SIDE } else { MAX_SIDE })
                    };
                    ui.add(
                        egui::Slider::new(width, 8..=max)
                            .logarithmic(true)
                            .text(tr(ru, "grid width", "ширина сетки")),
                    );
                }
                if let Some(g) = self
                    .target_aspect
                    .map(|a| Session::plan_grid(&self.c.source, a, self.width(), self.c.tiles, self.folder_count))
                {
                    let applied = self.session.as_ref().is_some_and(|s| s.grid == g);
                    ui.label(format!(
                        "{} × {} = {} {}{}",
                        g.width,
                        g.height,
                        g.len(),
                        if mobs {
                            tr(ru, "mobs", "мобов")
                        } else if folder {
                            tr(ru, "tiles", "плиток")
                        } else if cut {
                            tr(ru, "pieces", "кусочков")
                        } else {
                            tr(ru, "pixels", "пикселей")
                        },
                        if applied {
                            ""
                        } else {
                            tr(ru, "  (not applied)", "  (не применено)")
                        }
                    ));
                    if folder && !mobs {
                        let (n, slots) = (self.folder_count, g.len());
                        let note = match slots.cmp(&n) {
                            std::cmp::Ordering::Greater => format!(
                                "{n} {}, {} {}",
                                tr(ru, "pictures", "картинок"),
                                slots - n,
                                tr(ru, "repeated", "повторятся")
                            ),
                            std::cmp::Ordering::Less => format!(
                                "{n} {}, {} {}",
                                tr(ru, "pictures", "картинок"),
                                n - slots,
                                tr(ru, "left out", "не войдут")
                            ),
                            std::cmp::Ordering::Equal => format!("{n} {}", tr(ru, "pictures, each once", "картинок, каждая по разу")),
                        };
                        ui.weak(note);
                    }
                }
                ui.horizontal(|ui| {
                    if ui
                        .button(tr(ru, "⟲ Rebuild from scratch", "⟲ Пересобрать заново"))
                        .clicked()
                    {
                        actions.push(Action::Rebuild);
                    }
                    if self.building.is_some() {
                        ui.spinner();
                        ui.label(tr(ru, "loading…", "загрузка…"));
                    }
                });
            });
    }

    /// Building B or going back to A.
    fn direction_section(&mut self, ui: &mut egui::Ui, actions: &mut Vec<Action>) {
        let ru = self.c.ru;
        let heading_to_target = self.session.as_ref().is_none_or(|s| s.heading_to_target);
        egui::CollapsingHeader::new(tr(ru, "Direction", "Направление"))
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(
                            heading_to_target,
                            tr(ru, "▶ Build B", "▶ Собрать B"),
                        )
                        .clicked()
                    {
                        actions.push(Action::HeadTo(true));
                    }
                    if ui
                        .selectable_label(
                            !heading_to_target,
                            tr(ru, "◀ Back to A", "◀ Вернуть A"),
                        )
                        .clicked()
                    {
                        actions.push(Action::HeadTo(false));
                    }
                    if ui
                        .add_enabled(
                            self.session.is_some(),
                            egui::Button::new(tr(ru, "⟳ Replay", "⟳ Заново")),
                        )
                        .on_hover_text(tr(
                            ru,
                            "Resets pixels to the start of this transition and plays the morph cleanly toward the current assignment (without re-solving).",
                            "Возвращает пиксели в начало текущего перехода и чисто проигрывает превращение к уже найденному решению (без пересчёта).",
                        ))
                        .clicked()
                    {
                        actions.push(Action::Replay);
                    }
                });
            });
    }

    /// Who goes where: settings and progress of the solver.
    fn solver_section(&mut self, ui: &mut egui::Ui, actions: &mut Vec<Action>) {
        let ru = self.c.ru;
        egui::CollapsingHeader::new(tr(ru, "Assignment", "Кто куда летит")).default_open(true).show(ui, |ui| {
            let n = self.session.as_ref().map_or(0, |s| s.grid.len());
            let dim = self.session.as_ref().map_or(3, Session::dim);
            let moving = self.moving();
            ui.radio_value(&mut self.c.engine.mode, Mode::Swap, tr(ru, "Fast: parallel swaps", "Быстрый: параллельные обмены"));
            ui.add_enabled_ui(!moving, |ui| {
                ui.radio_value(&mut self.c.engine.mode, Mode::Exact, tr(ru, "Exact: Hungarian method", "Точный: венгерский алгоритм"))
                    .on_disabled_hover_text(tr(
                        ru,
                        "Live video, webcam and a drawn B always use fast parallel swaps",
                        "Для живого видео, вебкамеры и рисунка в B всегда используется быстрый режим",
                    ));
            });
            let est = exact_estimate_secs(n, dim);
            if !moving && est > EXACT_WARN_SECS {
                let color = if est > 3600.0 { egui::Color32::from_rgb(240, 110, 110) } else { egui::Color32::from_rgb(235, 190, 90) };
                ui.colored_label(
                    color,
                    format!(
                        "⚠ {} ~{}",
                        tr(ru, "exact solve for this size takes", "точный расчёт для этого размера займёт"),
                        human_duration(est, ru)
                    ),
                )
                .on_hover_text(tr(
                    ru,
                    "Rough estimate for a typical picture; the time grows with the cube of the pixel count. Switching back to the fast mode stops it.",
                    "Грубая оценка для обычной картинки; время растёт как куб числа пикселей. Переключение на быстрый режим прерывает расчёт.",
                ));
            }
            let grid = self.session.as_ref().map(|s| s.grid).or_else(|| {
                self.target_aspect
                    .map(|a| Session::plan_grid(&self.c.source, a, self.width(), self.c.tiles, self.folder_count))
            });
            let mut relative = self.c.engine.cost.relative;
            if ui
                .checkbox(&mut relative, tr(ru, "scale with the picture", "относительно размера картинки"))
                .on_hover_text(tr(
                    ru,
                    "On: distance penalty and swap radius are measured in parts of the picture, and swaps/s is given as for a 128×128 grid and grows with the pixel count, so all of them act alike at any grid size. Off: in pixels and plain swaps per second. Switching converts the values so nothing changes right now.",
                    "Вкл: штраф за расстояние и радиус обмена считаются в долях картинки, а перестановки/с задаются как для сетки 128×128 и растут с числом пикселей, поэтому всё действует одинаково при любом размере сетки. Выкл: в пикселях и в настоящих перестановках в секунду. При переключении значения пересчитываются, и сейчас ничего не меняется.",
                ))
                .changed()
            {
                let grid = grid.unwrap_or(teekas_pixel_core::Grid::new(128, 128));
                self.c.engine = self.c.engine.with_relative(relative, grid);
            }
            ui.horizontal(|ui| {
                ui.label(tr(ru, "Distance law:", "Штраф пути:"));
                let mut law = self.c.engine.cost.law;
                let changed = ui
                    .radio_value(&mut law, DistanceLaw::Quartic, tr(ru, "d⁴ (local flow)", "d⁴ (поток)"))
                    .on_hover_text(tr(
                        ru,
                        "Quartic (d⁴): short hops are nearly free, while cross-picture flights are heavily penalized — keeps movement local so the image melts in place instead of turning into noise.",
                        "Четвёртая степень (d⁴): короткие сдвиги почти бесплатны, а перелёты через всю картинку сильно штрафуются — пиксели перетекают локально без «песка» в середине перехода.",
                    ))
                    .changed()
                    | ui
                        .radio_value(&mut law, DistanceLaw::Quadratic, tr(ru, "d² (classic)", "d² (обычный)"))
                        .on_hover_text(tr(
                            ru,
                            "Quadratic (d²): classic L2 optimal transport with non-crossing straight paths.",
                            "Квадратичный (d²): классический оптимальный транспорт с непересекающимися траекториями.",
                        ))
                        .changed();
                if changed {
                    self.c.engine.cost = self.c.engine.cost.with_law(law);
                }
            });
            ui.add(
                egui::Slider::new(&mut self.c.engine.cost.distance_weight, 0.0..=100.0)
                    .logarithmic(true)
                    .smallest_positive(0.001)
                    .text(tr(ru, "distance penalty", "штраф за расстояние")),
            )
            .on_hover_text(tr(ru,
                "Higher: pixels prefer short hops to near neighbours. Lower: truer colours, longer flights.",
                "Больше: пиксели меняются с ближайшими соседями. Меньше: точнее цвета, но дальше полёт.",
            ));
            ui.add(
                egui::Slider::new(&mut self.c.importance, 0.0..=1.0).text(tr(ru, "importance map", "карта важности")),
            )
            .on_hover_text(tr(
                ru,
                "Colour accuracy matters more on edges and details, less on flat areas: background pixels stay put, only what forms the new shapes moves.",
                "Точность цвета важнее на контурах и деталях, меньше на ровных участках: фон остаётся на месте, двигается только то, что формирует новые формы.",
            ));
            ui.horizontal(|ui| {
                ui.add(
                    egui::Slider::new(&mut self.c.engine.moves_per_sec, 0.0..=10_000_000.0)
                        .logarithmic(true)
                        .smallest_positive(1.0)
                        .text(tr(ru, "swaps/s", "перестановок/с")),
                )
                .on_hover_text(tr(
                    ru,
                    "Speed limit for a slow, watchable transformation (0 = no limit). The most useful swaps go first. In exact mode the finished solution is applied at this pace. When scaling with the picture: as for a 128×128 grid, more on bigger ones.",
                    "Ограничение скорости для медленного красивого превращения (0 = без ограничения). Самые полезные перестановки идут первыми. В точном режиме готовое решение применяется с этой скоростью. Если «относительно размера»: как для сетки 128×128, на больших больше.",
                ));
                if let (true, Some(g)) = (self.c.engine.cost.relative && self.c.engine.moves_per_sec > 0.0, grid) {
                    ui.weak(format!("= {}", human(self.c.engine.swaps_per_sec(g) as f64)));
                }
            });
            if self.c.engine.mode == Mode::Swap {
                ui.horizontal(|ui| {
                    let engine = &mut self.c.engine;
                    let radius = if engine.cost.relative {
                        egui::Slider::new(&mut engine.max_radius, 0.0..=100.0)
                            .logarithmic(true)
                            .smallest_positive(0.1)
                            .suffix(" %")
                    } else {
                        egui::Slider::new(&mut engine.max_radius, 0.0..=MAX_SIDE as f32)
                            .logarithmic(true)
                            .smallest_positive(1.0)
                            .integer()
                    };
                    ui.add(radius.text(tr(ru, "swap radius", "радиус обмена")))
                        .on_hover_text(tr(
                            ru,
                            "Pixels only swap with partners at most this far away (0 = any), so changes spread locally. In percent of the picture's long side, or in pixels when not scaling with the picture.",
                            "Пиксели меняются только с партнёрами не дальше этого расстояния (0 = любое), изменения расходятся локально. В процентах длинной стороны картинки или в пикселях, если не «относительно размера».",
                        ));
                    if let (true, Some(g)) = (self.c.engine.cost.relative && self.c.engine.max_radius > 0.0, grid) {
                        ui.weak(format!("= {}", self.c.engine.radius_slots(g)));
                    }
                });
                ui.add(
                    egui::Slider::new(&mut self.c.engine.min_gain, 0.0..=0.5)
                        .logarithmic(true)
                        .smallest_positive(1e-5)
                        .text(tr(ru, "stop threshold", "порог остановки")),
                )
                .on_hover_text(tr(
                    ru,
                    "A swap is only made if it lowers the cost by more than this (0 = keep polishing). Higher stops sooner once only tiny tweaks remain.",
                    "Обмен засчитывается, только если снижает штраф больше чем на это значение (0 = улучшать без остановки). Выше — быстрее останавливается, когда остались только мелкие поправки.",
                ));
                ui.checkbox(&mut self.c.engine.anneal, tr(ru, "annealing (more exact)", "отжиг (точнее)")).on_hover_text(tr(
                    ru,
                    "Each new solve starts by sometimes accepting worse swaps, cooling down. Fixes stray pixels a single swap can't.",
                    "Каждый новый подбор сначала иногда принимает худшие обмены, постепенно остывая. Убирает застрявшие пиксели, которые одним обменом не исправить.",
                ));
            }
            ui.checkbox(&mut self.c.engine.paused, tr(ru, "pause solver", "пауза подбора"));

            if let Some(s) = &self.session {
                let st = s.engine.status();
                ui.horizontal(|ui| {
                    if st.finishing {
                        if ui.button(tr(ru, "▶ Keep going", "▶ Продолжай")).clicked() {
                            actions.push(Action::Finish(false));
                        }
                    } else if ui
                        .button(tr(ru, "⏹ Wrap up", "⏹ Заканчивай"))
                        .on_hover_text(tr(
                            ru,
                            "Swaps must gain more and more to be made: small ones stop first, then all of them, and the pixels settle into a clean picture. A slow exact reveal completes at once.",
                            "Обмены должны давать всё больший выигрыш: сначала прекращаются мелкие, потом все, и пиксели встают в чистую картинку. Медленное открытие точного решения завершается сразу.",
                        ))
                        .clicked()
                    {
                        actions.push(Action::Finish(true));
                    }
                });
                if st.exact_running {
                    let done = s.engine.exact_progress() as f64 / st.exact_total.max(1) as f64;
                    let elapsed = st.exact_started.map_or(0.0, |t| t.elapsed().as_secs_f64());
                    if self.exact_samples.last().is_some_and(|l| l.0 > elapsed) {
                        self.exact_samples.clear();
                    }
                    if self.exact_samples.last().is_none_or(|l| elapsed - l.0 >= 0.25) {
                        self.exact_samples.push((elapsed, done));
                    }
                    let left = match eta_secs(&self.exact_samples) {
                        Some(left) => human_duration(left, ru),
                        None => human_duration((exact_estimate_secs(n, dim) - elapsed).max(0.0), ru),
                    };
                    ui.add(egui::ProgressBar::new(done as f32).text(format!(
                        "{:.1}%  {}  · {} ~{left}",
                        done * 100.0,
                        human_duration(elapsed, ru),
                        tr(ru, "left", "осталось"),
                    )));
                }
                egui::Grid::new("stats").num_columns(2).show(ui, |ui| {
                    ui.label(tr(ru, "total cost", "суммарный штраф"));
                    ui.label(format!("{:.2}", st.cost));
                    ui.end_row();
                    if self.c.engine.mode == Mode::Swap {
                        ui.label(tr(ru, "pairs tested/s", "проверок пар/с"));
                        ui.label(human(st.attempted_per_sec));
                        ui.end_row();
                        ui.label(tr(ru, "swaps made/s", "обменов/с"));
                        ui.label(human(st.accepted_per_sec));
                        ui.end_row();
                    } else if let Some(t) = st.last_exact_secs {
                        ui.label(tr(ru, "last exact solve", "последний расчёт"));
                        ui.label(human_duration(t as f64, ru));
                        ui.end_row();
                    }
                    if st.reveal_left > 0 {
                        ui.label(tr(ru, "swaps left", "осталось перестановок"));
                        ui.label(human(st.reveal_left as f64));
                        ui.end_row();
                    }
                    if s.is_live() {
                        ui.label(tr(ru, "video frames", "кадров видео"));
                        ui.label(format!("{}", s.live_frames()));
                        ui.end_row();
                    }
                    ui.label(tr(ru, "state", "состояние"));
                    ui.label(if st.exact_running {
                        tr(ru, "solving", "считает")
                    } else if st.finishing && !st.converged {
                        tr(ru, "wrapping up", "заканчивает")
                    } else if st.annealing && self.c.engine.mode == Mode::Swap {
                        tr(ru, "annealing", "отжиг")
                    } else if st.converged {
                        tr(ru, "settled", "сошёлся")
                    } else {
                        tr(ru, "improving", "улучшает")
                    });
                    ui.end_row();
                });
            }
        });
    }

    /// How elements travel.
    fn physics_section(&mut self, ui: &mut egui::Ui) {
        let ru = self.c.ru;
        egui::CollapsingHeader::new(tr(ru, "Physics", "Физика"))
            .default_open(true)
            .show(ui, |ui| {
                let p = &mut self.c.physics;
                ui.horizontal(|ui| {
                    ui.label(tr(ru, "Preset:", "Пресет:"));
                    if ui
                        .selectable_label(*p == Physics::liquid(), tr(ru, "Liquid", "Жидкость"))
                        .clicked()
                    {
                        *p = Physics::liquid();
                    }
                    if ui
                        .selectable_label(*p == Physics::classic(), tr(ru, "Classic", "Классика"))
                        .clicked()
                    {
                        *p = Physics::classic();
                    }
                    if ui
                        .selectable_label(*p == Physics::live(), tr(ru, "Live video", "Живое видео"))
                        .clicked()
                    {
                        *p = Physics::live();
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(tr(ru, "Magnet:", "Магнит:"));
                    ui.radio_value(&mut p.magnet, MagnetMode::Melt, tr(ru, "Melt (t³)", "Плавление (t³)"))
                        .on_hover_text(tr(
                            ru,
                            "Starts gentle and ramps up cubically (t³) while pulling farther pixels harder: the picture melts into swirling streams before snapping into B.",
                            "Начинает мягко и нарастает по кубу времени (t³), сильнее тянет дальние пиксели: картинка сначала «плавится» в потоки, а потом резко собирается в B.",
                        ));
                    ui.radio_value(&mut p.magnet, MagnetMode::Linear, tr(ru, "Constant", "Постоянный"))
                        .on_hover_text(tr(
                            ru,
                            "Constant linear spring toward each pixel's target from the very first frame.",
                            "Постоянная линейная пружина к цели каждого пикселя с самого первого кадра.",
                        ));
                });
                if p.magnet == MagnetMode::Melt {
                    ui.add(
                        egui::Slider::new(&mut p.ramp, 0.03..=0.5)
                            .logarithmic(true)
                            .text(tr(ru, "melt ramp", "разгон магнита")),
                    )
                    .on_hover_text(tr(
                        ru,
                        "How quickly the magnet builds up: lower = longer dramatic melt before snapping, higher = faster transition.",
                        "Скорость нарастания магнита: меньше — дольше и плавнее «плавление» перед сборкой, больше — быстрее переход.",
                    ));
                }
                ui.add(
                    egui::Slider::new(&mut p.attraction, 0.1..=50.0)
                        .logarithmic(true)
                        .text(tr(ru, "magnet strength", "сила магнита")),
                );
                ui.add(egui::Slider::new(&mut p.viscosity, 0.0..=30.0).text(tr(
                    ru,
                    "viscosity",
                    "вязкость",
                )));
                ui.add(
                    egui::Slider::new(&mut p.max_speed, 0.02..=3.0)
                        .logarithmic(true)
                        .text(tr(ru, "max speed", "макс. скорость")),
                );
                ui.add(egui::Slider::new(&mut p.repulsion, 0.0..=200.0).text(tr(
                    ru,
                    "personal space",
                    "личное пространство",
                )));
                ui.add(egui::Slider::new(&mut p.radius, 0.1..=1.0).text(tr(
                    ru,
                    "its radius",
                    "его радиус",
                )));
                ui.add(
                    egui::Slider::new(&mut p.alignment, 0.0..=150.0)
                        .logarithmic(true)
                        .smallest_positive(0.5)
                        .text(tr(ru, "flocking", "стайность")),
                );
                ui.add(egui::Slider::new(&mut p.sidestep, 0.0..=1.5).text(tr(
                    ru,
                    "sidestep",
                    "объезд справа",
                )));
                ui.add(egui::Slider::new(&mut p.wall, 0.0..=300.0).text(tr(ru, "walls", "стенки")));
                ui.add(egui::Slider::new(&mut p.jitter, 0.0..=200.0).text(tr(
                    ru,
                    "unstick kick",
                    "пинок слипшихся",
                )));
                ui.add(
                    egui::Slider::new(&mut self.c.time_scale, 0.05..=4.0)
                        .logarithmic(true)
                        .text(tr(ru, "time speed", "скорость времени")),
                );
                ui.horizontal(|ui| {
                    ui.checkbox(
                        &mut self.c.physics_paused,
                        tr(ru, "pause (Space)", "пауза (пробел)"),
                    );
                    if ui.button(tr(ru, "Reset", "Сбросить")).clicked() {
                        self.c.physics = Physics::default();
                        self.c.time_scale = 1.0;
                    }
                });
            });
    }

    /// What the canvas shows, saving and recording.
    fn view_section(&mut self, ui: &mut egui::Ui, actions: &mut Vec<Action>) {
        let ru = self.c.ru;
        egui::CollapsingHeader::new(tr(ru, "View", "Вид"))
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.radio_value(
                        &mut self.c.render,
                        RenderMode::Voronoi,
                        tr(ru, "Voronoi", "Вороной"),
                    );
                    ui.radio_value(
                        &mut self.c.render,
                        RenderMode::Dots,
                        if self.c.source.is_collection() || self.c.tiles.cuts(&self.c.source) {
                            tr(ru, "Squares", "Квадраты")
                        } else {
                            tr(ru, "Dots", "Точки")
                        },
                    );
                });
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(self.png_done.is_none(), egui::Button::new(tr(ru, "Save PNG", "Сохранить PNG")))
                        .clicked()
                    {
                        actions.push(Action::Save);
                    }
                    if ui.button(tr(ru, "Reset camera", "Сбросить камеру")).clicked() {
                        actions.push(Action::ResetCamera);
                    }
                });
                ui.horizontal(|ui| {
                    if let Some(r) = &self.recording {
                        let secs = r.seconds() as u64;
                        let label = format!("⏹ {} {}:{:02}", tr(ru, "Stop", "Стоп"), secs / 60, secs % 60);
                        if ui.button(egui::RichText::new(label).color(egui::Color32::from_rgb(240, 110, 110))).clicked() {
                            actions.push(Action::Record(false));
                        }
                    } else {
                        let ready = self.session.is_some() && self.video_done.is_none() && self.building.is_none();
                        let button = ui
                            .add_enabled(ready, egui::Button::new(tr(ru, "⏺ Record video", "⏺ Записать видео")))
                            .on_hover_text(tr(
                                ru,
                                "Records the generated picture itself (without camera zoom or borders) to an mp4 next to the program through ffmpeg. In exact mode it replays the computed animation; in fast mode it restarts generation from scratch. Stops only when you click Stop. Needs ffmpeg in PATH.",
                                "Записывает саму картинку (без зума камеры и чёрных полей) в mp4 рядом с программой через ffmpeg. В точном режиме заново проигрывает готовое решение, в быстром — начинает генерацию заново. Останавливается только по кнопке «Стоп». Нужен ffmpeg в PATH.",
                            ))
                            .on_disabled_hover_text(if self.video_done.is_some() {
                                tr(ru, "Waiting for the previous video to be written", "Ждёт, пока запишется предыдущее видео")
                            } else {
                                tr(ru, "Waiting for the picture to load", "Ждёт загрузки картинки")
                            });
                        if button.clicked() {
                            actions.push(Action::Record(true));
                        }
                    }
                    if self.video_done.is_some() {
                        ui.spinner();
                        ui.label(tr(ru, "writing video…", "запись видео…"));
                    }
                });
                ui.weak(if self.session.as_ref().is_some_and(|s| s.drawn().is_some()) {
                    tr(
                        ru,
                        "Left button: paint · wheel: zoom · right button: move",
                        "Левая кнопка: рисовать · колесо: приблизить · правая: сдвиг",
                    )
                } else {
                    tr(
                        ru,
                        "Wheel: zoom · drag: move · double click: whole picture",
                        "Колесо: приблизить · перетаскивание: сдвиг · двойной клик: вся картинка",
                    )
                });
                let speed = if self.idle() { tr(ru, "at rest", "в покое").into() } else { format!("{:.0} FPS", self.fps) };
                ui.weak(speed);
            });
    }

    /// How a folder fills the grid; applies on the next rebuild.
    fn folder_settings(&mut self, ui: &mut egui::Ui) {
        let ru = self.c.ru;
        let t = &mut self.c.tiles;
        ui.horizontal(|ui| {
            ui.label(tr(ru, "Grid:", "Сетка:"));
            ui.radio_value(&mut t.grid_by, GridBy::Count, tr(ru, "by picture count", "по числу картинок"));
            ui.radio_value(&mut t.grid_by, GridBy::Width, tr(ru, "by width", "по ширине"));
        });
        ui.horizontal(|ui| {
            ui.label(tr(ru, "Order:", "Порядок:"));
            ui.radio_value(&mut t.order, Order::Random, tr(ru, "random", "случайно"));
            ui.radio_value(&mut t.order, Order::Name, tr(ru, "by name", "по имени"));
        })
        .response
        .on_hover_text(tr(
            ru,
            "How pictures lie in A, and which ones are repeated or left out when the grid has more or fewer slots than pictures. By name: the first are repeated, the last left out.",
            "Как картинки лежат в A и какие повторяются или не входят, если мест в сетке больше или меньше, чем картинок. По имени: повторяются первые, не входят последние.",
        ));
    }

    fn mob_settings(&mut self, ui: &mut egui::Ui, actions: &mut Vec<Action>) {
        let ru = self.c.ru;
        let before = self.c.tiles;
        self.floor_settings(ui, actions);
        let t = &mut self.c.tiles;
        ui.checkbox(&mut t.shrink, tr(ru, "shrink big mobs to one block", "уменьшать больших мобов до блока"))
            .on_hover_text(tr(
                ru,
                "Off: only mobs that are no wider than a block as they are. On: also sheep, cows, horses and so on, which gives far more colours.",
                "Выкл: только мобы, которые и так не шире блока. Вкл: ещё овцы, коровы, лошади и другие, цветов намного больше.",
            ));
        ui.checkbox(&mut t.suit, tr(ru, "as many of each kind as B needs", "каждого вида столько, сколько нужно B"))
            .on_hover_text(tr(
                ru,
                "On: more of the mobs whose colours B needs more of. Off: every kind of the palette equally. Either way they start scattered at random.",
                "Вкл: больше тех мобов, чьих цветов в B больше. Выкл: всех видов из палитры поровну. В начале они в любом случае раскиданы случайно.",
            ));
        ui.horizontal_wrapped(|ui| {
            ui.label(tr(ru, "Mobs face:", "Поворот:")).on_hover_text(tr(
                ru,
                "Which way mobs stand in B. On the run they always look where they go.",
                "Куда мобы смотрят, когда стоят в B. На бегу они всегда смотрят, куда бегут.",
            ));
            let choices = [
                (
                    Facing::Colour,
                    tr(ru, "by colour", "по цвету"),
                    tr(
                        ru,
                        "Each mob turns so that its colours match its place in B best. The most accurate picture.",
                        "Каждый моб встаёт так, чтобы его цвета лучше всего совпали с местом в B. Самая точная картинка.",
                    ),
                ),
                (
                    Facing::Lines,
                    tr(ru, "along lines", "вдоль линий"),
                    tr(ru, "Along the contours of B, like brush strokes", "Вдоль контуров B, как мазки кисти"),
                ),
                (Facing::Random, tr(ru, "at random", "случайно"), tr(ru, "Every which way", "Кто куда")),
                (Facing::Straight, tr(ru, "straight", "прямо"), tr(ru, "All heads up", "Все головой вверх")),
            ];
            for (value, name, hint) in choices {
                ui.radio_value(&mut t.facing, value, name).on_hover_text(hint);
            }
        });
        if t.shrink != before.shrink {
            // Counts the mobs again as well.
            actions.push(Action::Set(Side::Source, self.c.source.clone()));
        } else if (t.suit, t.facing) != (before.suit, before.facing) {
            actions.push(Action::Rebuild);
        }
        self.palette_settings(ui, actions);
        ui.add(
            egui::Slider::new(&mut self.c.run_speed, 1.0..=20.0)
                .logarithmic(true)
                .text(tr(ru, "run speed, blocks/s", "бег, блоков/с")),
        );
        let shows_mobs = self.applied.as_ref().is_some_and(|a| matches!(a.source, Picture::Mobs(_)));
        let ready = shows_mobs
            && self.building.is_none()
            && self.mobs_done.is_none()
            && !self.c.target.is_live()
            && self.session.as_ref().is_some_and(|s| s.heading_to_target);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(ready, egui::Button::new(tr(ru, "Export for Minecraft (.bin)", "Экспорт в Minecraft (.bin)")))
                .on_hover_text(tr(
                    ru,
                    "Saves where every mob stands and how it runs to its place. Put the file into the \"teekaspixel\" folder of the game, then press Escape → TeekasPixel there (needs the mod).",
                    "Сохраняет, где стоит каждый моб и как он бежит на своё место. Положи файл в папку «teekaspixel» рядом с игрой и открой там Escape → TeekasPixel (нужен мод).",
                ))
                .on_disabled_hover_text(tr(
                    ru,
                    "Needs a still B that is being built",
                    "Нужна неподвижная B, которая сейчас собирается",
                ))
                .clicked()
            {
                actions.push(Action::ExportMobs);
            }
            if self.mobs_done.is_some() {
                ui.spinner();
            }
        });
        if ready && self.session.as_ref().is_some_and(|s| !s.engine.status().converged) {
            ui.weak(tr(
                ru,
                "The solver is still improving, wait for \"settled\" to get the best picture",
                "Подбор ещё улучшает, дождись «сошёлся», чтобы картинка вышла лучше",
            ));
        }
    }

    /// The block mobs stand on.
    fn floor_settings(&mut self, ui: &mut egui::Ui, actions: &mut Vec<Action>) {
        let ru = self.c.ru;
        let icon = |i: usize| {
            let rows = (self.blocks.len() as u32).div_ceil(BLOCK_COLUMNS);
            let share = egui::vec2(1.0 / BLOCK_COLUMNS as f32, 1.0 / rows as f32);
            let at = egui::vec2((i as u32 % BLOCK_COLUMNS) as f32, (i as u32 / BLOCK_COLUMNS) as f32);
            let uv = egui::Rect::from_min_size((at * share).to_pos2(), share);
            self.block_icons.as_ref().map(|t| (t.id(), uv))
        };
        let draw = |ui: &mut egui::Ui, i: usize, side: f32| {
            let (rect, resp) = ui.allocate_exact_size(egui::Vec2::splat(side), egui::Sense::click());
            if let Some((id, uv)) = icon(i) {
                ui.painter().image(id, rect, uv, egui::Color32::WHITE);
            }
            (rect, resp)
        };
        let current = self.blocks.iter().position(|b| b.id == self.c.floor.id);
        ui.horizontal(|ui| {
            ui.label(tr(ru, "Floor:", "Фон:"));
            if let Some(i) = current {
                draw(ui, i, 20.0);
            }
            ui.strong(self.c.floor.name(ru));
            if self.blocks_rx.is_some() {
                ui.spinner();
            }
        });
        if self.blocks.is_empty() {
            return;
        }
        let mut chosen = None;
        egui::CollapsingHeader::new(format!("{}: {}", tr(ru, "Choose a block", "Выбрать блок"), self.blocks.len()))
            .id_salt("block_list")
            .show(ui, |ui| {
                if self.blocks.len() <= 2 {
                    ui.weak(format!(
                        "{} {}",
                        tr(ru, "The other blocks come from the game's files. Not found: Minecraft", "Остальные блоки берутся из файлов игры. Не найден Minecraft"),
                        blocks::GAME_VERSION
                    ));
                    let pick = egui::Button::new(tr(ru, "Show me the 1.21.1.jar…", "Указать 1.21.1.jar…"));
                    if ui.add_enabled(self.dialog.is_none() && self.blocks_rx.is_none(), pick).clicked() {
                        actions.push(Action::PickJar);
                    }
                }
                ui.add(egui::TextEdit::singleline(&mut self.c.block_search).hint_text(tr(ru, "search by name", "поиск по названию")));
                let wanted = self.c.block_search.trim().to_lowercase();
                egui::ScrollArea::vertical().id_salt("block_scroll").max_height(230.0).show(ui, |ui| {
                    // The scroll bars lie over the content.
                    ui.set_max_width(ui.available_width() - 16.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::Vec2::splat(3.0);
                        for (i, b) in self.blocks.iter().enumerate() {
                            if ![&b.en, &b.ru, &b.id].iter().any(|n| n.to_lowercase().contains(&wanted)) {
                                continue;
                            }
                            let (rect, resp) = draw(ui, i, 26.0);
                            if resp.hovered() || current == Some(i) {
                                ui.painter().rect_stroke(rect, 2.0, (2.0, ui.visuals().selection.bg_fill));
                            }
                            let resp = resp.on_hover_ui(|ui| {
                                ui.strong(b.name(ru));
                                draw(ui, i, 96.0);
                            });
                            if resp.clicked() && current != Some(i) {
                                chosen = Some(i);
                            }
                        }
                    });
                });
            });
        if let Some(i) = chosen {
            self.c.floor = self.blocks[i].clone();
            actions.push(Action::Rebuild);
        }
    }

    /// Which kinds of mobs the crowd is made of.
    fn palette_settings(&mut self, ui: &mut egui::Ui, actions: &mut Vec<Action>) {
        let ru = self.c.ru;
        let cards: &[Card] = self.session.as_ref().map_or(&[], |s| &s.cards);
        let k = &mut self.c.kinds;
        let before = k.by;
        ui.horizontal(|ui| {
            ui.label(tr(ru, "Palette:", "Палитра:"));
            ui.radio_value(&mut k.by, KindsBy::Best, tr(ru, "to suit B", "под B"))
                .on_hover_text(tr(
                    ru,
                    "The program finds the few kinds of mobs that build B best together",
                    "Программа сама находит несколько видов мобов, из которых вместе B выходит лучше всего",
                ));
            ui.radio_value(&mut k.by, KindsBy::All, tr(ru, "all mobs", "все мобы"));
            ui.radio_value(&mut k.by, KindsBy::Own, tr(ru, "my own", "своя"))
                .on_hover_text(tr(ru, "Click mobs below to add or remove them", "Кликай по мобам ниже, чтобы добавить или убрать"));
        });
        if k.by != before {
            if k.by == KindsBy::Own && k.own.is_empty() {
                k.own = cards.iter().filter(|c| c.chosen).map(|c| c.name.clone()).collect();
            }
            actions.push(Action::Rebuild);
        }
        if k.by == KindsBy::Best {
            let slider = ui.add(
                egui::Slider::new(&mut k.best, 1..=MAX_BEST_KINDS)
                    .logarithmic(true)
                    .text(tr(ru, "kinds of mobs", "видов мобов")),
            );
            if slider.drag_stopped() || (slider.changed() && !slider.dragged()) {
                actions.push(Action::Rebuild);
            }
            if self.c.target.is_live() || matches!(self.c.target, Picture::Drawing(_)) {
                ui.weak(tr(
                    ru,
                    "B keeps changing, so all mobs take part",
                    "B всё время меняется, поэтому участвуют все мобы",
                ));
            }
        }
        if cards.is_empty() {
            return;
        }
        let (mut inside, outside): (Vec<usize>, Vec<usize>) = (0..cards.len()).partition(|&i| match k.by {
            KindsBy::Own => k.own.contains(&cards[i].name),
            _ => cards[i].chosen,
        });
        inside.sort_by_key(|&i| std::cmp::Reverse(cards[i].count));
        let mut clicked = None;
        let lists = [
            (tr(ru, "In the palette", "В палитре"), &inside, k.by != KindsBy::All),
            (tr(ru, "Other mobs", "Остальные мобы"), &outside, false),
        ];
        for (n, (title, list, open)) in lists.into_iter().enumerate() {
            egui::CollapsingHeader::new(format!("{title}: {}", list.len()))
                .id_salt(("mob_list", n, open))
                .default_open(open)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::Vec2::splat(3.0);
                        for &i in list {
                            if mob_card(ui, ru, &cards[i], &self.mob_icons[i]).clicked() {
                                clicked = Some(i);
                            }
                        }
                    });
                });
        }
        if let Some(i) = clicked {
            let mut own: BTreeSet<String> = inside.iter().map(|&i| cards[i].name.clone()).collect();
            if !own.remove(&cards[i].name) {
                own.insert(cards[i].name.clone());
            }
            if !own.is_empty() {
                k.own = own;
                k.by = KindsBy::Own;
                actions.push(Action::Rebuild);
            }
        }
    }

    /// Options of tiles. They apply on the next rebuild, for mobs at once.
    fn tile_settings(&mut self, ui: &mut egui::Ui, actions: &mut Vec<Action>) {
        let ru = self.c.ru;
        let width = self.width();
        let mobs = matches!(self.c.source, Picture::Mobs(_));
        let t = &mut self.c.tiles;
        let before = (t.zones, t.tile_px);
        ui.horizontal(|ui| {
            ui.label(if mobs { tr(ru, "A mob is seen as:", "Моб видится как:") } else { tr(ru, "Zones:", "Зоны:") });
            for z in 1..=4 {
                ui.selectable_value(&mut t.zones, z, format!("{z}×{z}"));
            }
        })
        .response
        .on_hover_text(if mobs {
            tr(
                ru,
                "How many colours the program compares a mob with its place in B by. 1×1: only the mean colour. 4×4: also where the light and dark parts of the mob are. Hover a mob in the palette to see it the way the program does.",
                "По скольким цветам программа сравнивает моба с местом в B. 1×1: только по среднему цвету. 4×4: ещё и по тому, где у моба светлые и тёмные части. Наведи на моба в палитре, чтобы увидеть его глазами программы.",
            )
        } else {
            tr(
                ru,
                "A tile and a place in B are compared by the colours of this many zones: 1×1 only by the mean colour, 3×3 also by where the light and dark parts are. More zones: a sharper mosaic, a slower exact solve.",
                "Плитка и место в B сравниваются по цветам стольких зон: 1×1 только по среднему цвету, 3×3 ещё и по тому, где светлые и тёмные части. Больше зон: чётче мозаика, дольше точный расчёт.",
            )
        });
        ui.horizontal(|ui| {
            ui.label(tr(ru, "Tile:", "Плитка:"));
            for px in [16, 32, 64, 128] {
                ui.selectable_value(&mut t.tile_px, px, format!("{px}"));
            }
            ui.label("px");
        });
        if mobs && (t.zones, t.tile_px) != before {
            actions.push(Action::Rebuild);
        }
        let grid = self
            .target_aspect
            .map(|a| Session::plan_grid(&self.c.source, a, width, *t, self.folder_count));
        let (count, px) = match grid {
            Some(g) if t.cuts(&self.c.source) => (g.len(), t.piece_px(g)),
            Some(g) => (g.len().min(self.folder_count), t.tile_px),
            None => (self.folder_count, t.tile_px),
        };
        let mb = tiles::atlas_bytes(count, px) as f64 / (1 << 20) as f64;
        ui.weak(format!(
            "{}: ~{mb:.0} {}",
            tr(ru, "video memory for tiles", "видеопамять под плитки"),
            tr(ru, "MB", "МБ")
        ));
    }

    fn drawing_settings(&mut self, ui: &mut egui::Ui, actions: &mut Vec<Action>) {
        let ru = self.c.ru;
        let is_source = matches!(self.c.source, Picture::Drawing(_));
        ui.weak(if is_source {
                tr(
                    ru,
                    "Paint on the sheet: the paint slowly crawls off to build B. \"swaps/s\" below sets the pace.",
                    "Рисуй на листе: краска медленно расползается и собирает B. Темп задаёт «перестановок/с» ниже.",
                )
            } else {
                tr(
                    ru,
                    "Paint over A: pixels of the closest colours flow into the strokes. A has only its own colours to give.",
                    "Рисуй поверх A: к мазкам стекаются пиксели самых похожих цветов. Других цветов, кроме тех, что есть в A, не будет.",
                )
            });
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            if ui.color_edit_button_srgb(&mut self.c.color).changed() {
                self.c.eraser = false;
            }
            for c in SWATCHES {
                let (rect, resp) = ui.allocate_exact_size(egui::Vec2::splat(18.0), egui::Sense::click());
                ui.painter().rect_filled(rect, 3.0, egui::Color32::from_rgb(c[0], c[1], c[2]));
                if !self.c.eraser && self.c.color == c {
                    ui.painter().rect_stroke(rect.expand(1.0), 3.0, (2.0, ui.visuals().selection.bg_fill));
                }
                if resp.clicked() {
                    self.c.color = c;
                    self.c.eraser = false;
                }
            }
        });
        ui.add(
            egui::Slider::new(&mut self.c.brush_size, 0.5..=50.0)
                .logarithmic(true)
                .suffix(" %")
                .text(tr(ru, "brush size", "размер кисти")),
        );
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.c.eraser, tr(ru, "eraser", "ластик"));
            if ui
                .button(tr(ru, "Fill", "Залить"))
                .on_hover_text(tr(ru, "Covers the whole picture with this colour", "Закрашивает всю картинку этим цветом"))
                .clicked()
            {
                actions.push(Action::Fill);
            }
            let any = !self.drawing.is_empty();
            if ui
                .add_enabled(any, egui::Button::new(tr(ru, "Undo", "Отменить")))
                .on_hover_text("Ctrl+Z")
                .clicked()
            {
                actions.push(Action::Undo);
            }
            if ui.add_enabled(any, egui::Button::new(tr(ru, "Clear", "Очистить"))).clicked() {
                actions.push(Action::ClearDrawing);
            }
        });
        if is_source {
            ui.checkbox(
                &mut self.c.engine.paused,
                tr(ru, "let me finish drawing first", "сначала дорисую"),
            )
            .on_hover_text(tr(
                ru,
                "Keeps the paint in place until you untick it (same as \"pause solver\")",
                "Краска стоит на месте, пока не снимешь галочку (то же, что «пауза подбора»)",
            ));
        } else if self.width() > 512 {
            ui.weak(tr(
                ru,
                "Tip: the brush is smoother at width 512 and below",
                "Совет: до ширины 512 кисть идёт плавнее",
            ));
        }
    }

    fn live_settings(&mut self, ui: &mut egui::Ui, side: Side, actions: &mut Vec<Action>) {
        let ru = self.c.ru;
        let picture = self.picture(side).clone();
        let live = &mut self.c.live[side as usize];
        match picture {
            Picture::Camera(current) => {
                ui.horizontal(|ui| {
                    ui.label(tr(ru, "Device:", "Устройство:"));
                    egui::ComboBox::from_id_salt(("camera_device", side as u8))
                        .selected_text(&current)
                        .width(190.0)
                        .show_ui(ui, |ui| {
                            if self.cameras.is_empty() {
                                let _ = ui.selectable_label(true, &current);
                            } else {
                                for cam in &self.cameras {
                                    if ui.selectable_label(cam == &current, cam).clicked()
                                        && cam != &current
                                    {
                                        actions.push(Action::Set(
                                            side,
                                            Picture::Camera(cam.clone()),
                                        ));
                                    }
                                }
                            }
                        });
                    if ui
                        .add_enabled(self.cameras_rx.is_none(), egui::Button::new("↻"))
                        .on_hover_text(tr(ru, "Refresh camera list", "Обновить список камер"))
                        .clicked()
                    {
                        actions.push(Action::RefreshCameras);
                    }
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut live.mirror, tr(ru, "mirror", "зеркально"));
                    ui.checkbox(&mut live.paused, tr(ru, "freeze frame", "стоп-кадр"));
                });
            }
            Picture::Video(_) => {
                ui.horizontal(|ui| {
                    let pause_label = if live.paused {
                        tr(ru, "▶ Play video", "▶ Играть видео")
                    } else {
                        tr(ru, "⏸ Pause video", "⏸ Пауза видео")
                    };
                    if ui.button(pause_label).clicked() {
                        live.paused = !live.paused;
                    }
                    ui.checkbox(&mut live.looping, tr(ru, "loop", "повтор"));
                });
                ui.add(
                    egui::Slider::new(&mut live.speed, 0.25..=2.0)
                        .logarithmic(true)
                        .suffix("×")
                        .text(tr(ru, "video speed", "скорость видео")),
                );
            }
            _ => {}
        }
    }

    fn live_tip(&self, ui: &mut egui::Ui) {
        let ru = self.c.ru;
        if self.width() > 256 {
            ui.weak(tr(
                ru,
                "Tip: width 64–200 tracks live video much more smoothly",
                "Совет: для плавного живого видео лучше ширина 64–200",
            ));
        }
    }
}

/// Time left in an exact solve. Elapsed time grows like `done^p` with `p`
/// between ~1.5 and ~2.5 depending on the picture, so `p` is fitted from now
/// and the moment half as much time had passed.
fn eta_secs(samples: &[(f64, f64)]) -> Option<f64> {
    let &(t, r) = samples.last()?;
    if r < 0.05 || t < 2.0 {
        return None;
    }
    let &(t0, r0) = samples.get(samples.partition_point(|s| s.0 < t / 2.0))?;
    if r0 <= 0.0 || r0 >= r {
        return None;
    }
    let p = ((t / t0).ln() / (r / r0).ln()).clamp(1.0, 3.0);
    Some(t / r.powf(p) - t)
}

fn human_duration(secs: f64, ru: bool) -> String {
    let units: [(f64, &str, &str); 6] = [
        (365.25 * 86400.0, "years", "лет"),
        (86400.0, "days", "дн"),
        (3600.0, "h", "ч"),
        (60.0, "min", "мин"),
        (1.0, "s", "с"),
        (0.0, "s", "с"),
    ];
    let (size, en, r) = units.iter().copied().find(|(size, ..)| secs >= *size).unwrap_or(units[5]);
    let value = if size > 0.0 { secs / size } else { secs };
    let name = if ru { r } else { en };
    if value >= 100.0 {
        format!("{} {name}", human(value))
    } else if value >= 10.0 || size <= 1.0 {
        format!("{value:.0} {name}")
    } else {
        format!("{value:.1} {name}")
    }
}

fn human(v: f64) -> String {
    if v >= 1e6 {
        format!("{:.1} M", v / 1e6)
    } else if v >= 1e3 {
        format!("{:.1} k", v / 1e3)
    } else {
        format!("{v:.0}")
    }
}
