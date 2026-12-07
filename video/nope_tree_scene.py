"""3Blue1Brown-style Manim explainer for:
Position Blinds the Index: Four-Million-Token Sparse Attention on a Single 48 GB GPU (NoPE-Tree)
Haresh K — Forge (haresh@forge.inc)
"""
from manim import *
import numpy as np

# 3Blue1Brown inspired palette
BG = "#0E1117"
CYAN = "#58C4DD"
GOLD = "#F4D03F"
CORAL = "#FF6B6B"
GREEN = "#4ECDC4"
MUTED = "#8B949E"
WHITE_SOFT = "#E6EDF3"
BOX_DARK = "#161B22"


class NoPETreeExplainer(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.scene_1_hook()
        self.scene_2_bounding_box()
        self.scene_3_position_blinds_index()
        self.scene_4_shallow_tree()
        self.scene_5_cpu_offload()
        self.scene_6_results()

    def clear_scene(self, run_time=0.6):
        if self.mobjects:
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=run_time)

    # ------------------------------------------------------------------
    # Scene 1: Title & The 4-Million-Token Hook
    # ------------------------------------------------------------------
    def scene_1_hook(self):
        title = Text("Position Blinds the Index", font_size=54, weight=BOLD, color=WHITE_SOFT)
        subtitle = Text(
            "Four-Million-Token Sparse Attention on a Single 48 GB GPU",
            font_size=26,
            color=CYAN,
        ).next_to(title, DOWN, buff=0.35)
        author = Text(
            "NoPE-Tree  ·  Haresh K  ·  Forge",
            font_size=20,
            color=MUTED,
        ).next_to(subtitle, DOWN, buff=0.55)

        self.play(Write(title, run_time=1.3))
        self.play(FadeIn(subtitle, shift=UP * 0.2), FadeIn(author, shift=UP * 0.2), run_time=0.9)
        self.wait(1.6)
        self.play(FadeOut(title), FadeOut(subtitle), FadeOut(author), run_time=0.6)

        # 4M token strip showing 99.9% noise vs 3 glowing needles
        header = Text("At 4,000,000 tokens, dense attention compares 16 trillion pairs.", font_size=28, color=WHITE_SOFT).to_edge(UP, buff=0.7)
        strip = RoundedRectangle(width=12.0, height=0.75, corner_radius=0.12, fill_color="#1F2937", fill_opacity=1.0, stroke_color="#374151", stroke_width=2)
        ticks = VGroup(*[
            Line(strip.get_left() + RIGHT * (i * 0.24), strip.get_left() + RIGHT * (i * 0.24) + UP * 0.55, stroke_color="#334155", stroke_width=1.5).move_to(
                [strip.get_left()[0] + 0.12 + i * 0.24, 0, 0]
            )
            for i in range(50)
        ])
        len_lbl = Text("0                                                   2,000,000                                                   4,000,000 tokens", font_size=16, color=MUTED).next_to(strip, DOWN, buff=0.25)

        self.play(FadeIn(header), Create(strip), FadeIn(ticks), FadeIn(len_lbl), run_time=1.0)

        # 3 golden needles
        needle_xs = [-3.8, 0.2, 4.1]
        needles = VGroup(*[
            Rectangle(width=0.14, height=0.82, fill_color=GOLD, fill_opacity=1.0, stroke_width=0).move_to([x, 0, 0])
            for x in needle_xs
        ])
        needle_lbl = Text("Only ~0.10% of tokens carry the answer.", font_size=26, color=GOLD).next_to(len_lbl, DOWN, buff=0.65)
        self.play(FadeIn(needles, scale=1.5), Write(needle_lbl), run_time=1.0)
        self.play(strip.animate.set_fill(opacity=0.35), ticks.animate.set_opacity(0.25), run_time=0.8)
        self.wait(1.6)
        self.clear_scene()

    # ------------------------------------------------------------------
    # Scene 2: Exact Bounding-Box Upper Bound via Tensor Cores
    # ------------------------------------------------------------------
    def scene_2_bounding_box(self):
        header = Text("Idea: Bound every 64-token block with a geometric box", font_size=30, color=WHITE_SOFT).to_edge(UP, buff=0.55)
        self.play(FadeIn(header), run_time=0.7)

        # 2D coordinate plane on the left
        axes = Axes(x_range=[-3, 3, 1], y_range=[-3, 3, 1], x_length=4.8, y_length=4.8, tips=False,
                    axis_config={"color": "#334155", "stroke_width": 1.5}).shift(LEFT * 3.3 + DOWN * 0.35)
        rng = np.random.default_rng(7)
        pts = rng.normal(loc=[1.1, 0.9], scale=[0.55, 0.45], size=(18, 2))
        dots = VGroup(*[Dot(axes.c2p(x, y), radius=0.06, color=CYAN) for x, y in pts])

        xmin, ymin = pts.min(axis=0)
        xmax, ymax = pts.max(axis=0)
        xmid, ymid = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)

        box = Polygon(
            axes.c2p(xmin, ymin), axes.c2p(xmax, ymin), axes.c2p(xmax, ymax), axes.c2p(xmin, ymax),
            color=GOLD, stroke_width=2.5, fill_color=GOLD, fill_opacity=0.12,
        )
        mid_dot = Dot(axes.c2p(xmid, ymid), radius=0.08, color=GOLD)
        mid_lbl = MathTex(r"k^{\mathrm{mid}}_b", font_size=26, color=GOLD).next_to(mid_dot, UR, buff=0.12)
        rad_arrow = DoubleArrow(axes.c2p(xmid, ymin - 0.25), axes.c2p(xmax, ymin - 0.25), buff=0, color=GREEN, stroke_width=2.5, tip_length=0.15)
        rad_lbl = MathTex(r"k^{\mathrm{rad}}_b", font_size=24, color=GREEN).next_to(rad_arrow, DOWN, buff=0.1)

        self.play(Create(axes), FadeIn(dots, lag_ratio=0.04), run_time=1.0)
        self.play(Create(box), FadeIn(mid_dot), Write(mid_lbl), Create(rad_arrow), Write(rad_lbl), run_time=1.1)

        # Equations on the right
        eq1 = MathTex(
            r"\max_{k \in b}\; q \cdot k \;\le\; q \cdot k^{\mathrm{mid}}_b + \lambda\,|q| \cdot k^{\mathrm{rad}}_b",
            font_size=34,
            color=WHITE_SOFT,
        ).shift(RIGHT * 2.5 + UP * 1.1)
        eq1[0][13:20].set_color(GOLD)
        eq1[0][26:].set_color(GREEN)

        eq2 = MathTex(
            r"= \begin{bmatrix} q & \lambda|q| \end{bmatrix} \begin{bmatrix} k^{\mathrm{mid}}_b \\ k^{\mathrm{rad}}_b \end{bmatrix}",
            font_size=32,
            color=CYAN,
        ).next_to(eq1, DOWN, buff=0.55)

        note1 = Text("100% exact via one Tensor Core GEMM", font_size=22, color=WHITE_SOFT).next_to(eq2, DOWN, buff=0.55)
        note2 = Text("Damping λ = 0.10 prevents radius bloat on diverse prose", font_size=20, color=GOLD).next_to(note1, DOWN, buff=0.28)

        self.play(Write(eq1), run_time=1.2)
        self.play(TransformFromCopy(eq1, eq2), run_time=1.0)
        self.play(FadeIn(note1), FadeIn(note2), run_time=0.8)
        self.wait(2.0)
        self.clear_scene()

    # ------------------------------------------------------------------
    # Scene 3: The Aha Moment — Position Blinds the Index
    # ------------------------------------------------------------------
    def scene_3_position_blinds_index(self):
        header = Text("The Discovery: RoPE Rotation Blinds Bounding-Box Indexes", font_size=30, color=WHITE_SOFT).to_edge(UP, buff=0.5)
        self.play(FadeIn(header), run_time=0.7)

        # Left side: RoPE dims rotate -> box explodes
        left_title = Text("RoPE Dims (64 / 256)", font_size=24, color=CORAL).move_to([-3.3, 2.15, 0])
        ax_l = Axes(x_range=[-3, 3, 1], y_range=[-3, 3, 1], x_length=4.0, y_length=4.0, tips=False,
                    axis_config={"color": "#334155", "stroke_width": 1.2}).move_to([-3.3, -0.2, 0])

        # Right side: NoPE dims stay still -> box stays tight
        right_title = Text("NoPE Subspace (192 / 256 in Qwen3.5)", font_size=24, color=GREEN).move_to([3.3, 2.15, 0])
        ax_r = Axes(x_range=[-3, 3, 1], y_range=[-3, 3, 1], x_length=4.0, y_length=4.0, tips=False,
                    axis_config={"color": "#334155", "stroke_width": 1.2}).move_to([3.3, -0.2, 0])

        rng = np.random.default_rng(12)
        base_pts = rng.normal(loc=[1.4, 0.8], scale=[0.3, 0.25], size=(14, 2))

        # Left dots start clustered, then rotate across all angles
        dots_l = VGroup(*[Dot(ax_l.c2p(x, y), radius=0.055, color=CORAL) for x, y in base_pts])
        dots_r = VGroup(*[Dot(ax_r.c2p(x, y), radius=0.055, color=CYAN) for x, y in base_pts])

        xmin, ymin = base_pts.min(axis=0)
        xmax, ymax = base_pts.max(axis=0)
        box_l_small = Polygon(
            ax_l.c2p(xmin, ymin), ax_l.c2p(xmax, ymin), ax_l.c2p(xmax, ymax), ax_l.c2p(xmin, ymax),
            color=CORAL, stroke_width=2.5, fill_color=CORAL, fill_opacity=0.14,
        )
        box_r = Polygon(
            ax_r.c2p(xmin, ymin), ax_r.c2p(xmax, ymin), ax_r.c2p(xmax, ymax), ax_r.c2p(xmin, ymax),
            color=GREEN, stroke_width=2.5, fill_color=GREEN, fill_opacity=0.18,
        )

        self.play(FadeIn(left_title), FadeIn(right_title), Create(ax_l), Create(ax_r), FadeIn(dots_l), FadeIn(dots_r), Create(box_l_small), Create(box_r), run_time=1.0)

        # Rotate left dots by different angles (RoPE phase sweep across tokens)
        angles = np.linspace(0, 2 * np.pi, len(base_pts), endpoint=False)
        rot_pts = np.array([
            [x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)]
            for (x, y), a in zip(base_pts, angles)
        ])
        rxmin, rymin = rot_pts.min(axis=0)
        rxmax, rymax = rot_pts.max(axis=0)
        box_l_huge = Polygon(
            ax_l.c2p(rxmin, rymin), ax_l.c2p(rxmax, rymin), ax_l.c2p(rxmax, rymax), ax_l.c2p(rxmin, rymax),
            color=CORAL, stroke_width=3, fill_color=CORAL, fill_opacity=0.18,
        )

        anims = [dots_l[i].animate.move_to(ax_l.c2p(rot_pts[i, 0], rot_pts[i, 1])) for i in range(len(base_pts))]
        anims.append(Transform(box_l_small, box_l_huge))
        self.play(*anims, run_time=1.8)

        res_l = Text("Box bloats to [-max, +max] → 0/3 at 4M", font_size=20, color=CORAL).next_to(ax_l, DOWN, buff=0.3)
        res_r = Text("Box stays sharp → 3/3 (100%) at 4M!", font_size=20, color=GREEN).next_to(ax_r, DOWN, buff=0.3)
        self.play(Write(res_l), Write(res_r), run_time=0.9)
        self.wait(2.2)
        self.clear_scene()

    # ------------------------------------------------------------------
    # Scene 4: Shallow 2-Level NoPE-Tree vs Deep 4-Level Tree
    # ------------------------------------------------------------------
    def scene_4_shallow_tree(self):
        header = Text("Tight 2-Level NoPE-Tree: Never Merge > 1,024 Tokens", font_size=30, color=WHITE_SOFT).to_edge(UP, buff=0.5)
        self.play(FadeIn(header), run_time=0.7)

        # Left card: Deep 4-level tree fails
        c_left = RoundedRectangle(width=5.4, height=4.4, corner_radius=0.16, fill_color=BOX_DARK, fill_opacity=1, stroke_color=CORAL, stroke_width=2).shift(LEFT * 3.2 + DOWN * 0.3)
        t_left = VGroup(
            Text("4-Level Deep Tree", font_size=24, weight=BOLD, color=CORAL),
            Text("min_root_nodes = 64", font_size=18, color=MUTED),
            Text("Root covers 262,144 tokens", font_size=20, color=WHITE_SOFT),
            Text("Needles drown in radius bloat", font_size=18, color=MUTED),
            Text("4M Recall: 0 / 3  (0%)", font_size=24, weight=BOLD, color=CORAL),
        ).arrange(DOWN, buff=0.38).move_to(c_left.get_center())

        # Right card: Tight 2-level NoPE-Tree wins
        c_right = RoundedRectangle(width=5.8, height=4.4, corner_radius=0.16, fill_color=BOX_DARK, fill_opacity=1, stroke_color=GREEN, stroke_width=2.5).shift(RIGHT * 3.1 + DOWN * 0.3)
        t_right = VGroup(
            Text("NoPE-Tree (2-Level, Ours)", font_size=24, weight=BOLD, color=GREEN),
            Text("min_root_nodes = 4,096  (NoPE 192d)", font_size=18, color=CYAN),
            Text("Every node ≤ 1,024 tokens (256× tighter)", font_size=19, color=WHITE_SOFT),
            Text("Routing overhead < 0.1 ms / step", font_size=18, color=GOLD),
            Text("4M Recall: 3 / 3  (100% Exact!)", font_size=24, weight=BOLD, color=GREEN),
        ).arrange(DOWN, buff=0.38).move_to(c_right.get_center())

        self.play(FadeIn(c_left), FadeIn(t_left), run_time=0.9)
        self.play(FadeIn(c_right), FadeIn(t_right), run_time=1.0)
        self.wait(2.2)
        self.clear_scene()

    # ------------------------------------------------------------------
    # Scene 5: Breaking the 48 GB GPU Wall with CPU-Offloaded FP8 KV
    # ------------------------------------------------------------------
    def scene_5_cpu_offload(self):
        header = Text("Breaking the GPU Memory Wall: 4M Tokens in 15.2 GB VRAM", font_size=30, color=WHITE_SOFT).to_edge(UP, buff=0.5)
        self.play(FadeIn(header), run_time=0.7)

        cpu_box = RoundedRectangle(width=4.6, height=3.4, corner_radius=0.16, fill_color=BOX_DARK, fill_opacity=1, stroke_color=CYAN, stroke_width=2).shift(LEFT * 3.6 + DOWN * 0.2)
        cpu_txt = VGroup(
            Text("Pinned Host DDR5 RAM", font_size=22, weight=BOLD, color=CYAN),
            Text("99.9% Cold FP8 KV Cache", font_size=19, color=WHITE_SOFT),
            Text("65.5 GB for 4M tokens", font_size=20, color=GOLD),
            Text("0 GB GPU VRAM!", font_size=18, color=GREEN),
        ).arrange(DOWN, buff=0.28).move_to(cpu_box)

        gpu_box = RoundedRectangle(width=4.8, height=3.4, corner_radius=0.16, fill_color=BOX_DARK, fill_opacity=1, stroke_color=GREEN, stroke_width=2.5).shift(RIGHT * 3.5 + DOWN * 0.2)
        gpu_txt = VGroup(
            Text("Single L40S (48 GB GPU)", font_size=22, weight=BOLD, color=GREEN),
            Text("Qwen3.5-4B Weights: 9.0 GB", font_size=18, color=WHITE_SOFT),
            Text("4M NoPE-Tree Index: ~2.0 GB", font_size=18, color=CYAN),
            Text("Peak Total: 14.6–15.2 GB!", font_size=21, weight=BOLD, color=GOLD),
        ).arrange(DOWN, buff=0.28).move_to(gpu_box)

        dma_arrow = Arrow(cpu_box.get_right(), gpu_box.get_left(), color=GOLD, stroke_width=4, buff=0.15)
        dma_lbl = Text("DMA only ~16 MB\n(top-64 blocks)", font_size=17, color=GOLD).next_to(dma_arrow, UP, buff=0.15)
        parity_lbl = Text("Bitwise parity vs. GPU-resident FP8 KV: max diff = 0.000000", font_size=20, color=MUTED).to_edge(DOWN, buff=0.55)

        self.play(FadeIn(cpu_box), FadeIn(cpu_txt), FadeIn(gpu_box), FadeIn(gpu_txt), run_time=1.0)
        self.play(GrowArrow(dma_arrow), FadeIn(dma_lbl), FadeIn(parity_lbl), run_time=1.0)
        self.wait(2.4)
        self.clear_scene()

    # ------------------------------------------------------------------
    # Scene 6: Verified Results & Closing Card
    # ------------------------------------------------------------------
    def scene_6_results(self):
        header = Text("Verified Results (H100 / H200 / Single 48 GB L40S)", font_size=30, color=WHITE_SOFT).to_edge(UP, buff=0.5)
        self.play(FadeIn(header), run_time=0.6)

        cards_data = [
            ("LongBench v2 (Real Docs)", "41.7% = Dense Parity", "2.96× faster (36s vs 107s)", GREEN),
            ("WikiText-103 (Real Prose)", "6.739 vs 6.730 PPL", "+0.13% zero-shot @ 16K", CYAN),
            ("1M Single-Layer Prefill", "37.6× Faster", "Exact 2.0× linear scaling", GOLD),
            ("4M Reasoning & Live 3M L40S", "100% 3-Hop & Code", "14.6 GB VRAM on 1× L40S", CORAL),
        ]
        cards = VGroup()
        for title_s, big_s, sub_s, col in cards_data:
            rect = RoundedRectangle(width=5.6, height=2.05, corner_radius=0.14, fill_color=BOX_DARK, fill_opacity=1, stroke_color=col, stroke_width=2)
            txt = VGroup(
                Text(title_s, font_size=18, color=MUTED),
                Text(big_s, font_size=26, weight=BOLD, color=col),
                Text(sub_s, font_size=17, color=WHITE_SOFT),
            ).arrange(DOWN, buff=0.18).move_to(rect)
            cards.add(VGroup(rect, txt))

        cards.arrange_in_grid(rows=2, cols=2, buff=0.45).shift(DOWN * 0.25)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards], lag_ratio=0.18), run_time=1.4)
        self.wait(2.6)
        self.clear_scene()

        end_title = Text("NoPE-Tree", font_size=56, weight=BOLD, color=CYAN)
        end_sub = Text("Position Blinds the Index: 4M Sparse Attention on One 48 GB GPU", font_size=22, color=WHITE_SOFT).next_to(end_title, DOWN, buff=0.35)
        end_foot = Text("Haresh K  ·  Forge  ·  haresh@forge.inc", font_size=19, color=GOLD).next_to(end_sub, DOWN, buff=0.5)
        self.play(Write(end_title), FadeIn(end_sub), FadeIn(end_foot), run_time=1.2)
        self.wait(2.2)
