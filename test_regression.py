"""离线回归。鼠标与截图均由测试替代。"""
import unittest
from unittest.mock import patch
import numpy as np
import cv2
import slay_the_spire_bot as bot
import card_vision as vision
from map_vision import map_targets
from stats_summary import summarize


class Regression(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((720, 1280, 3), np.uint8)
        self.addCleanup(bot._stop_event.clear)
        self.replace(bot, "_map_tried", new=set())
        self.replace(bot, "_camp_attempt", new=None)
        self.replace(bot, "_last_image", new=None)
        self.replace(bot, "_capture_origin", new=None)
        self.replace(bot, "_card_pick_failures", new=0)
        self.replace(bot, "_card_skip_stage", new=None)
        self.replace(bot, "_reward_attempts", new={})
        self.replace(bot, "_loot_empty_rows", new=0)
        self.replace(bot, "_loot_until", new=0)
        self.replace(bot, "_card_pick_until", new=0)
        self.replace(bot, "_loot_debug_done", new=False)

    def replace(self, module, name, **kwargs):
        mock = patch.object(module, name, **kwargs)
        self.addCleanup(mock.stop)
        return mock.start()

    def test_escape(self):
        bot._on_esc()
        with self.assertRaises(KeyboardInterrupt):
            bot._wait(1)

    def test_focus(self):
        self.replace(bot, "find_game_window", return_value=tuple(bot.GAME_REGION))
        focus = self.replace(bot, "_game_is_foreground", return_value=False)
        click = self.replace(bot.pyautogui, "click")
        with self.assertRaises(bot.InputPaused):
            bot.click(100, 200)
        focus.return_value = True
        with self.assertRaises(bot.InputPaused):
            bot.click(-999, -999)
        click.assert_not_called()

    def test_card_selection(self):
        self.replace(bot, "_screen_text", return_value=[dict(text="选择一张牌", cx=500, cy=100)])
        self.replace(bot, "_wait")
        self.replace(bot, "click")
        save = self.replace(cv2, "imwrite", return_value=True)
        for _ in range(4):
            bot._claim_rewards(None, self.image)
        save.assert_called_once()
        with self.assertRaises(bot.InputPaused):
            bot._claim_rewards(None, self.image)

    def test_map(self):
        self.image[:] = 155
        cv2.circle(self.image, (700, 680), 24, (25, 20, 15), 5)
        cv2.circle(self.image, (800, 560), 17, (25, 20, 15), -1)
        self.assertEqual(map_targets(self.image), [])
        for i in range(3, 9):
            cv2.circle(self.image, (700+i*10, 680-i*12), 2, (25, 20, 15), -1)
        self.assertEqual(map_targets(self.image), [(800, 560)])
        self.replace(bot, "_screen_text", return_value=[dict(text="图例", cx=1100, cy=200)])
        self.replace(bot, "_wait")
        small = self.image.copy()
        cv2.circle(small, (800, 560), 17, (155,)*3, -1)
        cv2.circle(small, (800, 560), 13, (25, 20, 15), -1)
        self.replace(bot, "_map_frames", return_value=[small, self.image, small])
        click = self.replace(bot, "click")
        self.assertTrue(bot.run_out_of_combat(None, self.image))
        self.assertFalse(bot.run_out_of_combat(None, self.image))
        click.assert_called_once()

    def test_map_start_finds_multiple_pulses_without_a_ring(self):
        frames = []
        for r in (14, 17, 20, 18, 15):
            frame = np.full_like(self.image, 155)
            for point in ((540, 492), (620, 530), (700, 492), (870, 520)):
                cv2.circle(frame, point, r, (25, 20, 15), -1)
            cv2.circle(frame, (640, 390), 20, (25, 20, 15), -1)
            cv2.circle(frame, (1100, 380), r, (25, 20, 15), -1)
            frames.append(frame)
        self.assertEqual(map_targets(frames[-1], frames[:-1]),
                         [(620, 530), (700, 492), (540, 492), (870, 520)])
        scaled = [cv2.resize(f, (960, 540)) for f in frames]
        self.assertEqual(map_targets(scaled[-1], scaled[:-1])[0], (465, 398))
        # 首层底部会有变亮的“选择开始的房间”。不能把文字笔画当成路径。
        for i, frame in enumerate(frames):
            for x in range(600, 692, 10):
                cv2.rectangle(frame, (x, 697), (x+4, 703), (0, i*25, i*42), -1)
        self.assertEqual(len(map_targets(frames[-1], frames[:-1])), 4)
        # 下方能看到深色路线却见不到当前圈，不能按首层直接选。
        for frame in frames:
            for y in range(570, 671, 12):
                cv2.circle(frame, (620, y), 2, (25, 20, 15), -1)
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [])

    def test_map_requires_both_pulse_and_current_room_path(self):
        self.image[:] = 155
        ink = (25, 20, 15)
        cv2.circle(self.image, (600, 550), 24, ink, 5)
        cv2.circle(self.image, (600, 450), 17, ink, -1)
        for y in range(480, 525, 10):
            cv2.circle(self.image, (600, y), 2, ink, -1)
        self.assertEqual(map_targets(self.image), [(600, 450)])
        frames = []
        for value in (24, 43, 64, 47, 32):
            frame = self.image.copy()
            cv2.circle(frame, (720, 450), 17, (value,)*3, -1)
            frames.append(frame)
        # 静止房间有连线，闪烁房间没有连线，两者都不能选。
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [])
        for frame in frames:
            for i in range(3, 9):
                cv2.circle(frame, (600+i*12, 550-i*10), 2, ink, -1)
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [(720, 450)])
        self.assertEqual(map_targets(self.image, [self.image]*7), [])
        self.assertEqual(map_targets(frames[0], [self.image]*7), [])
        self.assertEqual(map_targets(frames[2], frames[:2]), [])  # 只变亮一次

    def test_map_rejects_unlinked_pulse_and_keeps_both_connected_branches(self):
        self.image[:] = 155
        ink = (25, 20, 15)
        cv2.circle(self.image, (600, 550), 24, ink, 5)
        for i in range(3, 8):
            cv2.circle(self.image, (600+i*10, 550-i*10), 2, ink, -1)
        frames = []
        for radius in (20, 16, 17, 21, 24):
            frame = self.image.copy()
            cv2.circle(frame, (700, 450), radius, ink, -1)
            # 轮廓稀疏的图标放大时也可能满足单帧的当前位置圈尺寸。
            cv2.circle(frame, (580, 450), radius, ink, 5)
            frames.append(frame)
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [(700, 450)])
        for frame in frames:
            for i in range(3, 8):
                cv2.circle(frame, (600-i*2, 550-i*10), 2, ink, -1)
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [(580, 450), (700, 450)])

    def test_map_follows_offset_dashes_only_from_latest_room(self):
        ink = (25, 20, 15)
        self.image[:] = 155
        cv2.circle(self.image, (785, 574), 24, ink, 5)
        cv2.circle(self.image, (892, 645), 24, ink, 5)
        for i in range(3, 8):
            cv2.circle(self.image, (785+i*11, 574+i*7), 2, ink, -1)
            cv2.circle(self.image, (892, 645-i*13), 2, ink, -1)
        frames = []
        for r in (14, 17, 20, 18, 15):
            frame = self.image.copy()
            cv2.circle(frame, (795, 456), r, ink, -1)
            cv2.circle(frame, (892, 515), r, ink, -1)  # 只连着下方的旧房间
            frames.append(frame)
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [])
        for frame in frames:
            for i in range(7):
                cv2.line(frame, (798+i, 543-i*11), (798+i, 538-i*11), ink, 1)
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [(795, 456)])
        self.assertEqual(map_targets(frames[-1]), [(795, 456)])
        # 进当前圈的路线不完整时，不从任一旧圈随意选路。
        for frame in frames:
            frame[590:633, 809:867] = 155
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [])

    def test_map_short_path_requires_a_stable_dash_between_rooms(self):
        ink = (25, 20, 15)
        frames = []
        for r in (16, 20, 23, 19, 15):
            frame = np.full_like(self.image, 155)
            cv2.circle(frame, (457, 492), 23, ink, 5)
            cv2.circle(frame, (454, 425), r, ink, -1)
            cv2.circle(frame, (514, 425), r, ink, -1)  # 旁边也闪，但没有路
            frames.append(frame)
        for kind, x, y, w, h in (
                ('dot', 458, 454, 2, 2), ('side', 469, 454, 2, 5),
                ('horizontal', 455, 454, 6, 2), ('faint', 458, 454, 2, 4),
                ('transient', 458, 454, 2, 4), ('linked', 458, 454, 2, 3)):
            with self.subTest(kind=kind):
                view = [f.copy() for f in frames]
                for frame in (view[-1:] if kind == 'transient' else view):
                    frame[y:y+h, x:x+w] = 100 if kind == 'faint' else ink
                expected = [(454, 425)] if kind == 'linked' else []
                self.assertEqual(map_targets(view[-1], view[:-1]), expected)

    def test_map_separates_two_close_pulses_before_checking_paths(self):
        ink = (25, 20, 15)
        frames = []
        for r in (16, 20, 23, 19, 15):
            frame = np.full_like(self.image, 155)
            for x in (600, 650):
                cv2.circle(frame, (x, 425), r, ink, -1)
            frames.append(frame)
        # 图标放大后仅隔三列，幕起点仍应找到两个中心。
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [(650, 425), (600, 425)])
        for frame in frames:
            cv2.circle(frame, (600, 491), 23, ink, 5)
            frame[455:461, 605:608] = ink
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [(600, 425)])
        # 中间没有纸面分隔时，不猜测两个中心。
        for frame in frames:
            frame[424:427, 615:636] = ink
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [])

    def test_map_small_pulses_are_not_clicked_in_the_middle(self):
        frames = []
        for r in (12, 15, 18, 15, 12):
            frame = np.full_like(self.image, 155)
            for x in (600, 640):
                cv2.circle(frame, (x, 425), r, (25, 20, 15), -1)
            frames.append(frame)
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [(640, 425), (600, 425)])
        # 右边只是单向放大，不应让两个图标共用左侧的闪烁证据。
        for frame, r in zip(frames, (12, 14, 15, 17, 18)):
            frame[:, 620:] = 155
            cv2.circle(frame, (640, 425), r, (25, 20, 15), -1)
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [])

    def test_map_short_link_into_current_ring_is_checked_too(self):
        ink = (25, 20, 15)
        frames = []
        for r in (15, 18, 21, 18, 15):
            frame = np.full_like(self.image, 155)
            cv2.circle(frame, (457, 572), 23, ink, 5)
            cv2.circle(frame, (455, 502), 23, ink, 5)
            cv2.circle(frame, (559, 410), r, ink, -1)
            for i in range(3, 9):
                cv2.circle(frame, (455+i*10, 502-i*9), 2, ink, -1)
            frames.append(frame)
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [])
        for frame in frames:
            frame[531:537, 458:460] = ink
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [(559, 410)])

    def test_map_no_dashes_between_two_nearby_icons(self):
        frames = []
        for r in (14, 17, 20, 18, 15):
            frame = np.full_like(self.image, 155)
            cv2.circle(frame, (600, 510), 24, (25, 20, 15), 5)
            cv2.circle(frame, (600, 445), r, (25, 20, 15), -1)
            frames.append(frame)
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [])

    def test_map_rejects_one_way_hover_and_displaced_icon(self):
        for movement in (False, True):
            frames = []
            for i, r in enumerate((13, 16, 19, 16, 13) if movement else (13, 15, 17, 19, 21)):
                frame = np.full_like(self.image, 155)
                cv2.circle(frame, (640, 400 + (i*4 if movement else 0)), r, (25, 20, 15), -1)
                frames.append(frame)
            self.assertEqual(map_targets(frames[-1], frames[:-1]), [])

    def test_map_does_not_click_during_scroll_or_scene_change(self):
        self.image[:] = 155
        self.replace(bot, "_screen_text", return_value=[dict(text="图例", cx=1100, cy=200)])
        self.replace(bot, "GAME_REGION", new=[0, 0, 1280, 720])
        self.replace(bot, "_require_input")
        self.replace(bot, "_wait")
        move = self.replace(bot.pyautogui, "moveTo")
        click = self.replace(bot, "click")
        grab = self.replace(bot, "grab_game")
        frames = []
        for i, r in enumerate((13, 15, 18, 20, 18, 16, 14, 13)):
            frame = self.image.copy()
            cv2.circle(frame, (720, 450), r, (25, 20, 15), -1)
            cv2.circle(frame, (600, 550+i*4), 24, (25, 20, 15), 5)
            frames.append(frame)
        grab.side_effect = frames
        self.assertFalse(bot.run_out_of_combat(None, self.image))
        move.assert_called_once()
        for frame in frames:
            frame[:, :660] = 155
            frame[:, 1020:] = 0
        grab.side_effect = frames
        self.assertFalse(bot.run_out_of_combat(None, self.image))
        click.assert_not_called()
        for frame in frames:
            frame[:, 1020:] = 155
        grab.side_effect = frames
        self.assertTrue(bot.run_out_of_combat(None, self.image))
        self.assertEqual(click.call_args.args[:2], (720, 450))

    def test_map_prefers_another_pulse_but_keeps_the_only_shop(self):
        ink = (25, 20, 15)
        paper = (155,)*3
        self.image[:] = paper

        def symbol(frame, x, y, size):
            cv2.rectangle(frame, (x-size, y-size), (x+size, y+size), ink, -1)
            cv2.circle(frame, (x, y), size//2, paper, -1)

        # 人造图例，第二行的形状只在商人节点上重复。
        for i in range(6):
            if i == 1:
                symbol(self.image, 1053, 327, 11)
            else:
                cv2.circle(self.image, (1053, 287+40*i), 10, ink, -1)
        frames = []
        for r in (17, 20, 22, 19, 16):
            frame = self.image.copy()
            symbol(frame, 640, 510, r)
            cv2.circle(frame, (780, 500), r, ink, -1)
            frames.append(frame)
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [(780, 500), (640, 510)])
        for frame in frames:
            frame[:, 750:810] = paper
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [(640, 510)])
        for frame, r in zip(frames, (17, 20, 22, 19, 16)):
            cv2.circle(frame, (780, 500), r, ink, -1)
            frame[:, 1000:] = paper
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [(640, 510), (780, 500)])

    def test_shop_skip_clears_last_route_and_can_continue(self):
        self.replace(bot, "_frame_origin", return_value=(117, 55))
        self.replace(bot, "_wait")
        click = self.replace(bot, "click")
        ocr = self.replace(bot, "_screen_text")
        bot._map_tried.add((720, 490))
        for scale in (1, .75, 1.25):
            frame = cv2.resize(self.image, None, fx=scale, fy=scale)
            ocr.return_value = [dict(text="跳过 商人", cx=1116*scale, cy=544*scale)]
            self.assertTrue(bot.run_out_of_combat(None, frame))
            self.assertEqual(click.call_count, 1)
            self.assertEqual(click.call_args.args[:2], (117+1116*scale, 55+544*scale))
            self.assertFalse(bot._map_tried)
            click.reset_mock()
        ocr.return_value = [dict(text="图例", cx=1110, cy=243)]
        self.replace(bot, "_map_frames", return_value=[self.image]*8)
        self.replace(bot, "map_targets", return_value=[(400, 460)])
        self.assertTrue(bot.run_out_of_combat(None, self.image))
        self.assertEqual(click.call_args.args[:2], (517, 515))

    def test_shop_split_button_and_inside_shop_exit(self):
        self.replace(bot, "_frame_origin", return_value=(0, 0))
        self.replace(bot, "_wait")
        click = self.replace(bot, "click")
        ocr = self.replace(bot, "_screen_text")
        ocr.return_value = [dict(text="商人", cx=1136, cy=544), dict(text="跳过", cx=1096, cy=544)]
        self.assertTrue(bot.run_out_of_combat(None, self.image))
        self.assertEqual(click.call_args.args[:2], (1116, 544))
        ocr.return_value = [dict(text="移除卡牌", cx=940, cy=410),
                            dict(text="离开", cx=83, cy=635)]
        self.assertTrue(bot.run_out_of_combat(None, self.image))
        self.assertEqual(click.call_args.args[:2], (83, 635))
        self.assertEqual(click.call_count, 2)

    def test_shop_ignores_event_text_and_other_skips(self):
        ocr = self.replace(bot, "_screen_text")
        self.replace(bot, "_wait")
        click = self.replace(bot, "click")
        for text in ("跳过", "跳过卡牌", "跳过奖励", "跳过药水", "跳过宝箱", "商人",
                     "是否跳过商人", "[离开]", "离开这片区域", "【跳过商人】"):
            ocr.return_value = [dict(text=text, cx=1116, cy=544)]
            self.assertFalse(bot._decide_shop(self.image), text)
        ocr.return_value = [dict(text="跳过商人", cx=640, cy=360),
                            dict(text="离开", cx=575, cy=600),
                            dict(text="商人", cx=1105, cy=330),
                            dict(text="跳过", cx=1096, cy=544)]
        self.assertFalse(bot._decide_shop(self.image))
        click.assert_not_called()

    def test_camp(self):
        labels = [dict(text="休息", cx=535, cy=347), dict(text="锻造", cx=736, cy=347)]
        self.replace(bot, "_wait")
        self.replace(bot, "_frame_origin", return_value=(0, 0))
        click = self.replace(bot, "click")
        self.assertFalse(bot._rest_at_camp(labels, self.image))
        self.image[240:320, 470:600] = (80, 170, 60)
        self.assertTrue(bot._rest_at_camp(labels, self.image))
        click.assert_called_once_with(535, 278, "营火休息", hover=True)

    def test_camp_waits_before_one_retry_and_prefers_proceed(self):
        labels = [dict(text="休 息", cx=535, cy=347), dict(text="锻造", cx=736, cy=347)]
        self.replace(bot, "_screen_text", return_value=labels)
        clock = self.replace(bot.time, "monotonic", return_value=40.)
        self.replace(bot, "_wait")
        self.replace(bot, "_frame_origin", return_value=(0, 0))
        click = self.replace(bot, "click")
        self.image[240:320, 470:600] = (80, 170, 60)
        self.assertTrue(bot.run_out_of_combat(None, self.image))
        clock.return_value += 2
        self.assertTrue(bot.run_out_of_combat(None, self.image))
        click.assert_called_once()
        clock.return_value += 2
        labels[0]["cy"] += 4
        self.assertTrue(bot.run_out_of_combat(None, self.image))
        self.assertEqual(click.call_count, 2)
        clock.return_value += 4
        with self.assertRaises(bot.InputPaused):
            bot.run_out_of_combat(None, self.image)
        self.assertEqual(click.call_count, 2)
        labels.append(dict(text="前 进", cx=1116, cy=544))
        self.assertTrue(bot.run_out_of_combat(None, self.image))
        self.assertEqual(click.call_args.args[:2], (1116, 544))
        self.assertIsNone(bot._camp_attempt)

    def test_camp_does_not_retry_a_moved_option(self):
        labels = [dict(text="休息", cx=535, cy=347), dict(text="锻造", cx=736, cy=347)]
        self.replace(bot, "_wait")
        click = self.replace(bot, "click")
        clock = self.replace(bot.time, "monotonic", return_value=10.)
        self.image[240:320, 470:670] = (80, 170, 60)
        self.assertTrue(bot._rest_at_camp(labels, self.image))
        clock.return_value += 4
        labels[0]["cx"] += 70
        with self.assertRaises(bot.InputPaused):
            bot._rest_at_camp(labels, self.image)
        click.assert_called_once()

    def test_cost(self):
        name = dict(text="痛击", cx=400, cy=600)
        self.assertEqual(vision._name_cost([], name, 1280, 720), 2)
        gem = dict(text="0", cx=335, cy=590)
        self.assertEqual(vision._name_cost([gem], name, 1280, 720), 0)
        self.assertEqual(vision._parse_entry([[], "1", "0.91"])[::2], ("1", .91))

    def test_hand_labels(self):
        items = [dict(text="进化", cx=600, cy=590),
                 dict(text="地精大块头", cx=900, cy=565)]
        cards = vision._extract_cards_by_name(items, 1280, 720)
        self.assertEqual([(c["name"], c["type"], c["cost"]) for c in cards],
                         [("进化", "能力", 1)])

    def combat(self, frames, threat=0, turns=None):
        self.replace(bot, "_game_is_foreground", return_value=True)
        self.replace(bot, "_read_battle_context", return_value=(0, threat, 50, 60))
        self.replace(bot, "_turn_state", return_value=((1100, 600), False, .95),
                     side_effect=turns)
        self.replace(bot, "_wait")
        self.replace(bot, "park_mouse")
        self.replace(bot, "grab_game", return_value=self.image)
        self.replace(bot, "play_card")
        self.replace(bot, "_deselect_card")
        self.replace(vision, "analyze", side_effect=frames)
        return bot._combat_play_by_ocr(None)

    def test_free_retry(self):
        hand = [dict(name="愤怒", type="攻击", cx=500, cy=600, cost=0)]
        data = self.combat([ValueError(), (hand, 0, []), (hand, 0, []), ([], 0, [])])
        self.assertEqual((data["cards_played"], data["attempts"]), (1, 2))
        self.assertEqual((data["target_failures"], data["ocr_failures"]), (1, 1))
        self.assertEqual(summarize([data])["retry_rate"], 50)

    def test_zero_energy_real_hand_and_upgrades(self):
        names = ["威吓", "活动肌肉+", "狂怒", "战斗专注", "全身撞击＋", "电击+", "双重释放+", "光束射线"]
        hand = vision._best_cards([dict(text=t, cx=230+i*104, cy=620)
                                  for i, t in enumerate(names)], 1280, 720)
        self.assertEqual(len(hand), len(names))
        self.assertTrue(all(bot._playable(c, 0) for c in hand))
        self.assertEqual(bot._target_plan(hand[0])[0], None)
        self.assertEqual(bot._target_plan(hand[4])[0], (0, 0))
        for title in ("全身撞击", "电击", "双重释放", "发掘", "疯狂"):
            self.assertEqual(vision._base_cost(title), 1)
            self.assertEqual(vision._base_cost(title+"+"), 0)

    def test_zero_energy_recheck_recovers_missing_skill(self):
        first = [dict(text="0/3", cx=131, cy=630), dict(text="26/26", cx=936, cy=540),
                 dict(text="打击", cx=390, cy=660), dict(text="打击", cx=508, cy=636)]
        retry = [dict(text="威吓", cx=896, cy=661)]
        self.replace(vision, "_ocr_crop", side_effect=[first, retry])
        cards, energy, foes = vision.analyze(self.image)
        self.assertEqual(energy, 0)
        self.assertEqual([c["name"] for c in cards], ["打击", "打击", "威吓"])
        self.assertEqual([c["name"] for c in cards if bot._playable(c, energy)], ["威吓"])
        self.assertEqual(foes[0]["hp"], "26/26")

    def test_zero_energy_recheck_can_correct_estimated_cost(self):
        first = [dict(text="0/3", cx=131, cy=630), dict(text="26/26", cx=936, cy=540),
                 dict(text="打击", cx=643, cy=623), dict(text="防御", cx=777, cy=635)]
        self.replace(vision, "_ocr_crop", side_effect=[first, [dict(text="0", cx=576, cy=614)]])
        cards, _, _ = vision.analyze(self.image)
        self.assertEqual([(c["name"], c["cost"]) for c in cards], [("打击", 0), ("防御", 1)])

    def test_zero_energy_plays_free_chain_then_stops(self):
        strike = dict(name="打击", type="攻击", cx=400, cy=610, cost=1)
        paid = dict(strike, name="重刃", cx=550, cost=2)
        anger = dict(strike, name="愤怒", cx=675, cost=0)
        intimidate = dict(strike, name="威吓", type="技能", cx=900, cost=0)
        foes = [dict(cx=820, cy=430, hp="40/48")]
        stats = self.combat([([strike, paid], 1, foes),
                             ([paid, anger, intimidate], 0, foes),
                             ([paid, dict(intimidate, cx=720)], 0, foes),
                             ([paid], 0, foes)])
        self.assertEqual((stats["attempts"], stats["cards_played"], stats["energy_used"]), (3, 3, 1))
        self.assertEqual([c.kwargs["label"] for c in bot.play_card.call_args_list],
                         ["打击[攻击]", "愤怒[攻击]", "威吓[技能]"])
        self.assertEqual(bot.play_card.call_args.args, ((720, 610), bot.player_target()))

    def test_zero_energy_draw_repositions_even_when_first_scan_empty(self):
        before = self.image.copy()
        self.image[583:686, 420:730] = 250
        self.replace(bot, "_settled_frame", side_effect=[before, self.image])
        draw = dict(name="耸肩无视", type="技能", cx=430, cy=611, cost=1)
        free = dict(name="愤怒", type="攻击", cx=673, cy=610, cost=0)
        foes = [dict(cx=851, cy=456, hp="26/40")]
        result = self.combat([([draw], 1, foes), ([], 0, foes),
                              ([free], 0, foes), ([], 0, foes)])
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(bot.play_card.call_args.args[0], (673, 610))

    def test_zero_energy_skips_unknown_cost_and_nonplayable(self):
        foe = dict(cx=815, cy=448, hp="25/25")
        hand = [dict(name="打击", type="攻击", cx=500, cy=620, cost=1),
                dict(name="旋风斩", type="攻击", cx=630, cy=620, cost=None),
                dict(name="伤口", type="状态", cx=765, cy=620, cost=0),
                dict(name="悔恨", type="诅咒", cx=890, cy=620, cost=0)]
        stats = self.combat([(hand, 0, [foe])])
        self.assertEqual(stats["attempts"], 0)
        bot.play_card.assert_not_called()

    def test_zero_energy_refund_reopens_paid_attacks(self):
        hp_card = dict(name="放血", type="技能", cx=480, cy=600, cost=0)
        hit = dict(name="痛击", type="攻击", cx=720, cy=600, cost=2)
        foes = [dict(cx=821, cy=419, hp="40/44")]
        for hp in (3, 1, None):
            self.assertFalse(bot._choose_order([hp_card], foes, hp=hp, energy=0))
        stats = self.combat([([hp_card, hit], 0, foes), ([hit], 2, foes), ([], 0, foes)])
        self.assertEqual([c.kwargs["label"] for c in bot.play_card.call_args_list],
                         ["放血[技能]", "痛击[攻击]"])
        self.assertEqual(stats["energy_used"], 2)

    def test_zero_energy_no_bloodletting_for_idle_energy(self):
        hp_card = dict(name="放血", type="技能", cx=480, cy=600, cost=0)
        stats = self.combat([([hp_card], 0, [])])
        self.assertEqual(stats["attempts"], 0)
        bot.play_card.assert_not_called()

    def test_zero_energy_support_precedes_attack(self):
        flex = dict(name="活动肌肉", type="技能", cost=0)
        anger = dict(name="愤怒", type="攻击", cost=0)
        foes = [dict(cx=800, cy=420, hp="32/45")]
        self.assertIs(bot._choose_order([anger, flex], foes, energy=0)[0], flex)

    def test_zero_energy_reads_gem_without_confusing_neighbor(self):
        hit = dict(text="打击", cx=643, cy=623)
        gem = dict(text="０", cx=576, cy=614)
        self.assertEqual(vision._name_cost([gem], hit, 1280, 720), 0)
        self.assertEqual(vision._name_cost([dict(gem, cx=465)], hit, 1280, 720), 1)
        self.assertEqual(vision._name_cost([dict(gem, text="2")], dict(hit, text="威吓"), 1280, 720), 2)
        cv2.circle(self.image, (576, 614), 13, (50, 165, 225), -1)
        cv2.circle(self.image, (576, 614), 9, (40, 40, 40), -1)
        cv2.ellipse(self.image, (576, 614), (4, 6), 0, 0, 360, (50, 244, 68), 2)
        self.assertEqual(vision._best_cards([hit], 1280, 720, self.image)[0]["cost"], 0)
        self.assertEqual(vision._best_cards([dict(hit, cx=777)], 1280, 720, self.image)[0]["cost"], 1)
        self.assertEqual(vision._best_cards([hit, dict(gem, text="1")], 1280, 720, self.image)[0]["cost"], 1)

    def test_blind(self):
        data = self.combat([RuntimeError()] * 3)
        self.assertEqual(data["mode"], "blind")
        self.assertEqual(data["ocr_failures"], 3)
        self.assertEqual(data["cards_played"], 0)

    def test_animation(self):
        self.replace(bot, "_game_is_foreground", return_value=True)
        self.replace(bot, "_turn_state", return_value=((1100, 600), False, .95))
        self.replace(bot, "_wait")
        self.replace(bot, "park_mouse")
        self.replace(bot, "grab_game", return_value=self.image)
        self.replace(vision, "analyze", return_value=([], None, []))
        blind = self.replace(bot, "_combat_play_blind")
        self.assertEqual(bot.run_combat(None, (0, 0), self.image)["attempts"], 0)
        blind.assert_not_called()

    def test_initial_ocr_error(self):
        self.replace(bot, "_game_is_foreground", return_value=True)
        self.replace(bot, "_wait")
        self.replace(bot, "park_mouse")
        self.replace(bot, "grab_game", return_value=self.image)
        self.replace(bot, "window_size_ok", return_value=True)
        self.replace(bot, "_turn_state", side_effect=[
            ((1100, 600), False, .95), (None, False, .2)])
        self.replace(bot, "_combat_play_by_ocr", return_value={"ocr_failures": 1})
        self.replace(vision, "analyze", side_effect=[ValueError(), ([{}], 3, [])])
        self.assertEqual(bot.run_combat(None, (0, 0), self.image)["ocr_failures"], 2)

    def test_combo(self):
        strike = dict(name="打击", type="攻击", cost=1)
        cards = [dict(name="防御", type="技能", cost=1), strike, strike.copy()]
        foes = [dict(cx=800, cy=420, hp="12/40")]
        self.assertEqual(bot._choose_order(cards, foes, 40, 30, energy=2)[0]["name"], "打击")
        self.assertEqual(bot._choose_order(cards, foes, 40, 30, energy=1)[0]["name"], "防御")

    def test_energy_is_not_player_hp(self):
        items = [dict(text="3/8", cx=315, cy=505)]
        self.assertIsNone(vision._extract_energy(items, 1280, 720))
        items.append(dict(text="0/3", cx=118, cy=595))
        self.assertEqual(vision._extract_energy(items, 1280, 720), 0)

    def test_partial_hand_retry(self):
        strike = dict(text="打击", cx=450, cy=590)
        defend = dict(text="防御", cx=600, cy=590)
        first = [strike, dict(text="1/3", cx=118, cy=595),
                 dict(text="12/40", cx=820, cy=486)]
        scan = self.replace(vision, "_ocr_crop", side_effect=[first, [strike, defend]])
        cards, energy, foes = vision.analyze(self.image)
        self.assertEqual([c["name"] for c in cards], ["打击", "防御"])
        self.assertEqual((energy, foes[0]["hp"], scan.call_count), (1, "12/40", 2))

    def test_turn_button_offsets(self):
        self.replace(bot, "GAME_REGION", new=(15, 55, 1280, 720))
        match = self.replace(bot, "find_template", return_value=(True, 215, 155, .95))
        self.assertEqual(bot._turn_state(self.image)[0], (1111, 659))
        match.return_value = (False, 0, 0, .5)
        scan = self.replace(vision, "_ocr_crop", return_value=[
            dict(text="结 束 回 合", cx=1100, cy=618)])
        self.assertEqual(bot._turn_state(self.image)[0], (1115, 655))
        for t in ("敌 方 回 合", "敌人回合"):
            scan.return_value = [dict(text=t)]
            self.assertEqual(bot._turn_state(self.image)[:2], (None, True))

    def test_enemy_button_ocr_during_attack(self):
        self.replace(bot, "find_template", return_value=(False, 0, 0, .29))
        scan = self.replace(vision, "_ocr_crop", return_value=[
            dict(text="敌 方 回 台", cx=1093, cy=618)])
        self.assertEqual(bot._turn_state(self.image)[:2], (None, True))
        scan.return_value = [dict(text="回台", cx=1093, cy=618)]
        self.assertEqual(bot._turn_state(self.image)[:2], (None, False))

    def _offline_main(self, turns, labels):
        # 只跑主循环的判定逻辑，不接触窗口、输入、截图文件或真实统计。
        for name in ("restore_game_if_minimized", "pin_game_window", "refresh_game_region",
                     "raise_game_window", "park_mouse", "_phase", "_wait"):
            self.replace(bot, name)
        self.replace(bot, "_find_game_hwnd", return_value=1)
        self.replace(bot, "_game_is_foreground", return_value=True)
        self.replace(bot, "_maybe_unpause", return_value=False)
        self.replace(bot, "pyautogui")
        self.replace(bot, "log")
        self.replace(bot.mss, "mss")
        self.replace(bot, "STARTUP_COUNTDOWN", new=0)
        self.replace(bot, "STATS_ENABLED", new=False)
        self.replace(bot, "_battle_start", new=1.)
        self.replace(bot, "_pending_upgrade", new=None)
        self.replace(bot, "grab_game", return_value=self.image)
        self.replace(bot, "_turn_state", side_effect=[*turns, KeyboardInterrupt])
        self.replace(bot, "_screen_text", side_effect=labels)
        combat = self.replace(bot, "run_combat", return_value={"attempts": 1})
        other = self.replace(bot, "run_out_of_combat", return_value=False)
        save = self.replace(cv2, "imwrite")
        return combat, other, save

    def test_enemy_turn_then_single_miss_does_not_stop_or_click(self):
        enemy, unknown = (None, True, .62), (None, False, .29)
        player = ((1100, 600), False, .95)
        combat, other, save = self._offline_main(
            [enemy]*16 + [unknown]*4 + [player],
            [[], [], [dict(text="敌方 回台", cx=1093, cy=618)], []])
        bot.main()
        combat.assert_called_once()
        other.assert_not_called()
        save.assert_not_called()

    def test_alternating_enemy_and_unreadable_turns_still_time_out(self):
        combat, other, _ = self._offline_main(
            [(None, True, .62), (None, False, .29)]*16, [[]]*16)
        with self.assertRaises(SystemExit) as stop:
            bot.main()
        self.assertEqual(stop.exception.code, 2)
        combat.assert_not_called()
        other.assert_not_called()

    def test_starting_during_enemy_turn_waits_for_deal(self):
        combat, other, _ = self._offline_main(
            [(None, True, .64), (None, False, .30), ((1100, 600), False, .95)], [[]])
        bot._battle_start = None
        bot.main()
        combat.assert_called_once()
        other.assert_not_called()

    def test_long_enemy_turn_can_finish_with_rewards(self):
        combat, other, save = self._offline_main(
            [(None, True, .62)]*31 + [(None, False, .29)],
            [[dict(text="太好了！", cx=640, cy=200)]])
        flush = self.replace(bot, "_flush_stats")
        other.return_value = True
        bot.main()
        flush.assert_called_once()
        other.assert_called_once()
        combat.assert_not_called()
        save.assert_not_called()

    def test_unknown_battle_frames_have_a_separate_limit(self):
        combat, other, save = self._offline_main([(None, False, .29)]*16, [[]]*16)
        with self.assertRaises(SystemExit) as stop:
            bot.main()
        self.assertEqual(stop.exception.code, 2)
        self.assertEqual(other.call_count, 16 - bot.NON_COMBAT_GRACE + 1)
        combat.assert_not_called()
        save.assert_called_once()

    def test_transition_stops_input(self):
        hand = [dict(name="打击", type="攻击", cx=500, cy=600, cost=1)]
        stats = self.combat([(hand, 2, [])], turns=[
            ((1100, 600), False, .95), (None, True, .6)])
        self.assertTrue(stats["lost_turn"])
        bot.play_card.assert_called_once()
        vision.analyze.assert_called_once()
        bot._deselect_card.assert_not_called()

    def test_empty_hand_requires_player_button(self):
        self.replace(bot, "_game_is_foreground", return_value=True)
        self.replace(bot, "_wait")
        self.replace(bot, "park_mouse")
        self.replace(bot, "grab_game", return_value=self.image)
        self.replace(vision, "analyze", return_value=([], 0, []))
        self.replace(bot, "_turn_state", side_effect=[
            (None, True, .5), ((1112, 602), False, .9)])
        click = self.replace(bot, "_click_end_turn")
        bot.run_combat(None, (0, 0), self.image)
        click.assert_not_called()
        bot.run_combat(None, (0, 0), self.image)
        click.assert_called_once_with(None, (1112, 602))

    def test_blacklisted_attack_does_not_cancel_defense(self):
        hand = [dict(name="打击", type="攻击", cx=400, cy=600, cost=1),
                dict(name="防御", type="技能", cx=500, cy=600, cost=1),
                dict(name="进化", type="能力", cx=600, cy=600, cost=1)]
        foes = [dict(cx=800, cy=420, hp="6/40")]
        # 三次攻击落空后必须立即改用防御，不应继续进攻或使用能力。
        result = self.combat([(hand, 1, foes)] * 4 + [([], 0, foes)], threat=50)
        self.assertEqual((result["attempts"], result["target_failures"]), (4, 3))
        self.assertEqual([c.args[0] for c in bot.play_card.call_args_list[:3]],
                         [(400, 600)] * 3)
        self.assertEqual(bot.play_card.call_args.args, ((500, 600), bot.player_target()))

    def test_retry_offset_stays_with_card(self):
        hand = [dict(name="痛击", type="攻击", cx=400, cy=600, cost=2),
                dict(name="打击", type="攻击", cx=500, cy=600, cost=1)]
        foes = [dict(cx=800, cy=420, hp="40/40")]
        changed = [dict(hand[0], cost=3), hand[1]]
        self.combat([(hand, 2, foes), (changed, 2, foes), ([], 1, foes)])
        self.assertEqual(bot.play_card.call_args.args, ((500, 600), (800, 420)))

    def test_same_card_moving_across_bucket_keeps_retry_limit(self):
        self.replace(bot, "GAME_REGION", new=(0, 0, 1280, 720))
        foes = [dict(cx=800, cy=420, hp="11/30")]
        frames = [([dict(name="打击", type="攻击", cx=x, cy=600, cost=1)], 1, foes)
                  for x in (399, 400, 399, 401, 398, 400)]
        stats = self.combat(frames)
        self.assertEqual((stats["attempts"], stats["target_failures"]), (3, 3))
        self.assertEqual([c.args[1] for c in bot.play_card.call_args_list],
                         [(800, 420), (800, 435), (800, 405)])

    def test_drag_waits_at_target_after_release(self):
        events = []
        self.replace(bot, "_require_input")
        self.replace(bot, "_wait", side_effect=events.append)
        self.replace(bot.pyautogui, "moveTo")
        self.replace(bot.pyautogui, "mouseDown")
        self.replace(bot.ctypes.windll.user32, "mouse_event",
                     side_effect=lambda *_: events.append("up"))
        bot.play_card((500, 620), (810, 450))
        self.assertEqual(events[-2], "up")
        self.assertGreaterEqual(events[-1], .15)

    def test_defense_value_and_cost(self):
        cards = [dict(name="防御", type="技能", cost=1),
                 dict(name="防御+", type="技能", cost=1),
                 dict(name="火焰屏障", type="技能", cost=2)]
        for damage, best in [(8, "防御+"), (12, "火焰屏障")]:
            order = bot._choose_order(cards, [], threat=damage, hp=12, energy=2)
            self.assertEqual(order[0]["name"], best)

    def test_defeat(self):
        self.assertFalse(bot._is_defeat([dict(text="失败")]))
        self.assertTrue(bot._is_defeat([dict(text="失败"), dict(text="主菜单")]))

    def test_frame_origin_drag(self):
        self.replace(bot, "GAME_REGION", new=(643, 477, 1280, 720))
        self.replace(bot, "_capture_origin", new=(640, 440))
        hand = [dict(name="打击", type="攻击", cx=600, cy=625, cost=1)]
        enemy = [dict(cx=963, cy=482, hp="12/40")]
        self.combat([(hand, 1, enemy), ([], 0, enemy)])
        src, dst = bot.play_card.call_args.args
        self.assertEqual(bot.rel_to_abs(src), (1240, 1065))
        self.assertEqual(bot.rel_to_abs(dst), (1603, 922))

    def test_mss_resets_frame_origin(self):
        self.replace(bot, "GAME_REGION", new=(643, 477, 1280, 720))
        self.replace(bot, "_capture_origin", new=(640, 440))
        self.replace(bot, "grab_game_printwindow", return_value=None)
        self.replace(bot, "grab_game_mss", return_value=self.image)
        bot.grab_game(object())
        self.assertEqual(bot._frame_to_client(600, 625), (600, 625))

    @unittest.skipUnless(bot._WIN_OK, "仅 Windows 有 PrintWindow")
    def test_capture_releases_native_handles_on_error(self):
        self.replace(bot, "_find_game_hwnd", return_value=1)
        user = self.replace(bot, "_capture_user")
        gdi = self.replace(bot, "_capture_gdi")

        def rect(hwnd, ptr):
            ptr._obj.right, ptr._obj.bottom = 1280, 720
            return True

        user.GetClientRect.side_effect = rect
        user.GetDC.return_value = 11
        user.PrintWindow.side_effect = OSError("capture failed")
        gdi.CreateCompatibleDC.return_value = 12
        gdi.CreateCompatibleBitmap.return_value = 13
        gdi.SelectObject.return_value = 14
        self.assertIsNone(bot.grab_game_printwindow())
        self.assertEqual([c.args for c in gdi.SelectObject.call_args_list],
                         [(12, 13), (12, 14)])
        gdi.DeleteDC.assert_called_once_with(12)
        gdi.DeleteObject.assert_called_once_with(13)
        user.ReleaseDC.assert_called_once_with(1, 11)

    def test_end_turn_uses_updated_location(self):
        self.replace(bot, "GAME_REGION", new=(0, 0, 1280, 720))
        self.replace(bot, "_wait")
        self.replace(bot, "park_mouse")
        self.replace(bot, "grab_game", return_value=self.image)
        self.replace(bot, "_turn_state", side_effect=[
            ((1093, 581), False, .91), (None, True, .65)])
        click = self.replace(bot, "click")
        self.assertTrue(bot._click_end_turn(None, (1100, 620)))
        self.assertEqual([c.args for c in click.call_args_list], [(1100, 620), (1093, 563)])

    def test_frame_origin_button(self):
        self.replace(bot, "_capture_origin", new=(640, 440))
        self.replace(bot, "GAME_REGION", new=(643, 477, 1280, 720))
        self.replace(cv2, "imread", return_value=np.zeros((20, 40, 3), np.uint8))
        self.replace(cv2, "matchTemplate", return_value=np.array([[1.]], np.float32))
        self.assertEqual(bot._turn_state(self.image)[0], (1556, 954))
        self.replace(bot, "find_template", return_value=(False, 0, 0, .4))
        self.replace(vision, "_ocr_crop", return_value=[
            dict(text="结束回合", cx=1096, cy=618)])
        self.assertEqual(bot._turn_state(self.image)[0], (1736, 1040))

    def test_player_hp_is_frame_local(self):
        self.replace(bot, "_last_hp_seen", new=None)
        items = [dict(text="23/88", cx=318, cy=550),
                 dict(text="3/3", cx=128, cy=618),
                 dict(text="12/40", cx=960, cy=521),
                 dict(text="打击", cx=430, cy=620),
                 dict(text="防御", cx=603, cy=610)]
        self.replace(vision, "_ocr_regions", return_value=items)
        ocr = self.replace(vision, "ocr_all", return_value=[dict(text="22/88")])
        vision.analyze(self.image)
        self.assertEqual(bot._read_battle_context(self.image, [])[2:], (23, 88))
        ocr.assert_not_called()
        self.assertEqual(bot._read_battle_context(self.image.copy(), [])[2:], (22, 88))
        ocr.assert_called_once()

    def test_hand_wait(self):
        self.replace(bot.time, "monotonic", return_value=0)
        wait = self.replace(bot, "_wait")
        changed = self.image.copy()
        changed[590:670, 420:750] = 255
        grab = self.replace(bot, "grab_game", return_value=changed)
        self.assertIs(bot._settled_frame(None, self.image, 0), changed)
        self.assertEqual(grab.call_count, 3)
        wait.assert_called_with(.44)
        for seq in ([self.image]*7, [changed, self.image]*3+[changed]):
            grab.side_effect = seq
            bot._settled_frame(None, self.image, 0)
            wait.assert_called_with(.85)

    def test_draw_moves_the_hand_during_ocr(self):
        before = self.image.copy()
        self.image[580:700, 380:740] = 250
        self.replace(bot, "_settled_frame", side_effect=[before, self.image])
        draw = dict(name="耸肩无视", type="技能", cx=430, cy=611, cost=1)
        strike = dict(name="打击", type="攻击", cx=600, cy=610, cost=1)
        ready = dict(strike, cx=720)
        foes = [dict(cx=851, cy=456, hp="26/40")]
        data = self.combat([([strike, draw], 2, foes), ([strike], 1, foes),
                            ([ready], 1, foes), ([], 0, foes)], threat=10)
        self.assertEqual((data["attempts"], data["cards_played"]), (2, 2))
        self.assertEqual(bot.play_card.call_args.args[0], (720, 610))

    def test_recheck_threat_after_removing_one_attacker(self):
        strike = dict(name="打击", type="攻击", cx=600, cy=610, cost=1)
        defend = dict(name="防御", type="技能", cx=430, cy=611, cost=1)
        foes = [dict(cx=660, cy=450, hp="6/22"), dict(cx=900, cy=450, hp="26/30")]
        first = [strike, defend, dict(strike, cx=750)]
        frames = [(first, 2, foes), ([defend, strike], 1, foes[1:]), ([], 0, foes[1:])]
        self.replace(bot, "_game_is_foreground", return_value=True)
        self.replace(bot, "_read_battle_context", side_effect=[(1, 12, 20, 80), (0, 0, 20, 80)])
        self.replace(bot, "_turn_state", return_value=((1100, 600), False, .95))
        self.replace(bot, "_wait")
        self.replace(bot, "park_mouse")
        self.replace(bot, "grab_game", return_value=self.image)
        self.replace(bot, "play_card")
        self.replace(vision, "analyze", side_effect=frames)
        bot._combat_play_by_ocr(None)
        self.assertEqual([c.args[0] for c in bot.play_card.call_args_list],
                         [(600, 610), (600, 610)])

    def test_known_skill_retry(self):
        hand = [dict(name="燃烧契约", type="技能", cx=441, cy=610, cost=1)]
        data = self.combat([(hand, 1, [])] * 3)
        self.assertEqual((data["attempts"], data["target_failures"]), (2, 2))
        for call in bot.play_card.call_args_list:
            self.assertEqual(call.args[1], bot.player_target())

    def test_blind_stops_on_transition(self):
        self.replace(bot, "grab_game", return_value=self.image)
        self.replace(bot, "_turn_state", side_effect=[
            ((1100, 600), False, .95), (None, True, .56)])
        play = self.replace(bot, "play_card")
        self.replace(bot, "park_mouse")
        self.assertEqual(bot._combat_play_blind(None)["attempts"], 1)
        play.assert_called_once()

    def test_initial_energy_unclear(self):
        self.replace(bot, "_game_is_foreground", return_value=True)
        self.replace(bot, "_wait")
        self.replace(bot, "park_mouse")
        self.replace(bot, "grab_game", return_value=self.image)
        self.replace(bot, "window_size_ok", return_value=True)
        self.replace(bot, "_turn_state", side_effect=[
            ((1100, 600), False, .95), (None, False, .2)])
        run = self.replace(bot, "_combat_play_by_ocr", return_value={"ocr_failures": 0})
        hand = [dict(name="打击", type="攻击", cx=500, cy=600, cost=1)]
        self.replace(vision, "analyze", side_effect=[(hand, None, []), (hand, 2, [])])
        bot.run_combat(None, (0, 0), self.image)
        self.assertEqual(run.call_args.args[1][2], 2)

    def test_energy_recovers_after_animation(self):
        strike = [dict(name="打击", type="攻击", cx=600, cy=605, cost=1)]
        data = self.combat([(strike, 2, []), (strike, None, []),
                            (strike, 1, []), ([], 0, [])])
        self.assertEqual((data["cards_played"], data["energy_used"]), (2, 2))
        self.assertEqual(data["target_failures"], 0)

    def test_multi_enemy_plan(self):
        foes = [dict(cx=700, cy=450, hp="4/10"), dict(cx=960, cy=450, hp="10/14")]
        bash = dict(name="痛击", type="攻击", cost=2)
        strike = dict(name="打击", type="攻击", cost=1)
        self.assertIs(bot._choose_order([bash, strike], foes, energy=2)[0], strike)
        cleave = dict(name="顺劈斩+", type="攻击", cost=1)
        hand = [strike, dict(name="防御", type="技能", cost=1), cleave]
        self.assertIs(bot._choose_order(hand, foes, threat=22, hp=10, energy=1)[0], cleave)

    def test_two_card_defense(self):
        cards = [dict(name="火焰屏障", type="技能", cost=2),
                 dict(name="防御+", type="技能", cost=1),
                 dict(name="铁斩波", type="攻击", cost=1)]
        self.assertEqual(bot._defense_plan(cards, 13, 2), (cards[1], cards[2]))
        self.assertEqual(bot._defense_plan(cards, 13, 1), (cards[1],))
        self.assertEqual(bot._defense_plan(cards, 0, 3), ())

    def test_reward_selection(self):
        items = [dict(text="选择一张牌", cx=630, cy=135),
                 dict(text="技能", cx=420, cy=435), dict(text="技能", cx=643, cy=430),
                 dict(text="燃烧契约", cx=420, cy=230), dict(text="耸肩", cx=649, cy=222)]
        self.replace(bot, "_frame_origin", return_value=(0, 0))
        self.replace(bot, "_screen_text", return_value=items)
        self.replace(bot, "_wait")
        click = self.replace(bot, "click")
        self.assertTrue(bot._claim_rewards(None, self.image))
        click.assert_called_once_with(643, 430, "选卡")

    def test_unclaimed_reward_does_not_hide_other_rows(self):
        items = [dict(text="好好搜刮！", cx=630, cy=185),
                 dict(text="药水", cx=530, cy=310), dict(text="25金币", cx=520, cy=380)]
        self.replace(bot, "_frame_origin", return_value=(0, 0))
        self.replace(bot, "_screen_text", return_value=items)
        self.replace(bot, "_wait")
        click = self.replace(bot, "click")
        for _ in range(3):
            self.assertTrue(bot._claim_rewards(None, self.image))
        self.assertEqual(click.call_args.args, (520, 380))
        items.pop()
        with self.assertRaises(bot.InputPaused):
            bot._claim_rewards(None, self.image)
        self.assertEqual(click.call_count, 3)

    def potion_frame(self, filled, y=59):
        frame = self.image.copy()
        cv2.ellipse(frame, (171, y-2), (10, 7), 0, 0, 360, (25, 40, 215), -1)
        for i, occupied in enumerate(filled):
            x = 360+38*i
            if occupied:
                cv2.circle(frame, (x, y), 9, (215, 215, 215) if i == 0 else (220, 140, 50), -1)
            else:
                cv2.line(frame, (x-7, y+7), (x+7, y-7), (128, 120, 110), 7)
        return frame

    def test_potion_slots_client_and_title_bar(self):
        self.assertFalse(bot._potion_slots(self.image))
        healing = self.potion_frame([True]*3)
        cv2.ellipse(healing, (171, 57), (10, 7), 0, 0, 360, (55, 215, 245), -1)
        self.assertEqual(sum(s.filled for s in bot._potion_slots(healing)), 3)
        for filled in ([True, True, False], [False, True], [True]*3+[False, False]):
            for y, scale in ((22, 1), (59, .75), (59, 1.5)):
                f = cv2.resize(self.potion_frame(filled, y), None, fx=scale, fy=scale)
                slots = bot._potion_slots(f)
                self.assertEqual([s.filled for s in slots], filled)
                self.assertAlmostEqual(slots[0].x, 360*scale, delta=2)
                self.assertAlmostEqual(slots[0].y, y*scale, delta=2)

    def test_full_potion_slots_leave_other_rewards_available(self):
        frame = self.potion_frame([True]*3)
        items = [dict(text="太好了！", cx=640, cy=210), dict(text="类固醇药水", cx=596, cy=317),
                 dict(text="小血瓶", cx=570, cy=384), dict(text="11金币", cx=555, cy=451),
                 dict(text="将一张卡牌加入你的牌组中", cx=655, cy=510),
                 dict(text="跳过奖励", cx=1116, cy=543)]
        self.replace(bot, "_screen_text", return_value=items)
        self.replace(bot, "_frame_origin", return_value=(13, 20))
        self.replace(bot, "_wait")
        click = self.replace(bot, "click")
        for x in (570, 555, 655):
            self.assertTrue(bot._claim_rewards(None, frame))
            self.assertEqual(click.call_args.args[0], x+13)
            items.pop(2)
        items[-1]["text"] = "跳过 药水"
        self.assertTrue(bot._battle_ended(items[-1:]))
        self.assertTrue(bot._claim_rewards(None, frame))
        self.assertEqual(click.call_args.args, (1129, 563))
        self.assertEqual(click.call_args.kwargs["label"], "跳过药水")
        with self.assertRaises(bot.InputPaused):
            bot._claim_rewards(None, frame)
        self.assertEqual(click.call_count, 4)

    def test_potion_with_space_and_full_belt(self):
        items = [dict(text="熔炉的祝福", cx=592, cy=318),
                 dict(text="跳过药水", cx=1116, cy=544)]
        self.replace(bot, "_screen_text", return_value=items)
        self.replace(bot, "_frame_origin", return_value=(0, 0))
        self.replace(bot, "_wait")
        click = self.replace(bot, "click")
        for filled in ([True, False, True], [True, True, True, True, False], [True]*3):
            self.assertTrue(bot._claim_rewards(None, self.potion_frame(filled)))
        self.assertEqual([c.args[:2] for c in click.call_args_list],
                         [(592, 318), (592, 318), (1116, 544)])

    def test_full_potion_slots_never_skip_all(self):
        self.replace(bot, "_screen_text", return_value=[
            dict(text="精炼混沌", cx=591, cy=318), dict(text="跳过奖励", cx=1116, cy=544)])
        click = self.replace(bot, "click")
        frame = self.potion_frame([True]*3)
        for _ in range(2):
            self.assertTrue(bot._claim_rewards(None, frame))
        with self.assertRaises(bot.InputPaused):
            bot._claim_rewards(None, frame)
        click.assert_not_called()

    def test_potion_damage_needs_matching_digits_after_padding(self):
        patch = self.image[:20, :40]
        patch[4:16, 10:18] = 255
        ocr = self.replace(vision, "ocr_all", side_effect=[[], [dict(text="99")],
                                                        [], [dict(text="94")]])
        self.assertEqual(bot._hud_number(patch), 9)
        self.assertGreater(ocr.call_args.args[0].shape[0], 20)
        self.assertIsNone(bot._hud_number(patch))

    def test_potion_order_health_block_and_lethal(self):
        foe = dict(cx=815, cy=446, hp="73/80")
        defend = dict(type="技能", name="防御", cost=1)
        strike = dict(type="攻击", name="打击", cost=1)
        plan = bot._potion_order([defend, strike], 3, [foe], 11, 80, 21, True)
        self.assertIn("鲜血药水", plan)
        self.assertIn("格挡药水", plan)
        self.assertNotIn("鲜血药水", bot._potion_order([strike], 3, [foe], 79, 80, 0, True))
        self.assertFalse(bot._potion_order([defend], 3, [foe], 80, 80, 5, False))
        self.assertFalse(bot._potion_order([strike], 3, [dict(foe, hp="6/80")], 8, 80, 12, True))
        self.assertFalse(bot._potion_order([strike], 3, [foe], None, 80, 22, True))

    def test_potion_menu_requires_name_and_two_buttons(self):
        slot = bot._PotionSlot(360, 59, True)
        items = [("精炼混沌", 167, 82), ("饮用", 1, 107), ("丢弃", 0, 182)]
        text = self.replace(bot, "_potion_text", return_value=items)
        self.image[160:175, 350:370] = 230
        self.assertEqual(bot._potion_button(self.image, slot, "精炼混沌"), ("饮用", 361, 166))
        self.assertIsNone(bot._potion_button(self.image, slot, "鲜血药水"))
        for partial in (items[:2], items[::2], items[1:], items + [items[1]],
                        [items[0], ("饮用", 0, 182), ("丢弃", 0, 107)]):
            text.return_value = partial
            self.assertIsNone(bot._potion_button(self.image, slot, "精炼混沌"))
        text.return_value = items
        self.image[160:175, 350:370] = (25, 40, 255)
        self.assertIsNone(bot._potion_button(self.image, slot, "精炼混沌"))

    def test_potion_throw_rejects_wrong_action_or_discard(self):
        slot = bot._PotionSlot(360, 59, True)
        self.image[160:175, 350:370] = 230
        title = ("火焰药水", 167, 82)
        throw = ("投掷", 0, 107)
        discard = ("丢弃", 0, 182)
        text = self.replace(bot, "_potion_text", return_value=[title, throw, discard])
        self.assertEqual(bot._potion_button(self.image, slot, title[0]), ("投掷", 360, 166))
        for items in ([title, throw], [title, ("饮用", 0, 107), discard],
                      [title, throw, ("丢弃", 0, 107), discard],
                      [("鲜血药水", 167, 82), throw, discard]):
            text.return_value = items
            self.assertIsNone(bot._potion_button(self.image, slot, items[0][0]))

    def _throw_case(self, name="火焰药水", fresh_hp="18/40", consumed=True, stuck=False):
        frame = self.potion_frame([True, False, False])
        menu = frame.copy()
        menu[160:175, 350:370] = 230
        after = self.potion_frame([False]*3) if consumed else frame
        cards = [dict(type="攻击", name="打击", cost=1)]
        foes = [dict(cx=705, cy=447, hp="15/40", block=10),
                dict(cx=946, cy=450, hp="18/40", block=0)]
        self.replace(bot, "_frame_origin", return_value=(10, 20))
        self.replace(bot, "_enemy_intents", return_value=(1, 21, 0))
        self.replace(bot, "_hover_potion_name", return_value=name)
        self.replace(bot, "_turn_state", return_value=((1100, 600), False, .95))
        self.replace(bot, "_potion_text", side_effect=[
            [(name, 167, 82), ("投掷", 0, 107), ("丢弃", 0, 182)], [("丢弃", 0, 182)] if stuck else []])
        self.replace(bot, "_screen_text", return_value=[dict(text=fresh_hp, cx=947, cy=510)])
        frames = [frame, menu, menu] + ([] if name == "爆炸药水" else [frame, frame]) + [after]
        self.replace(bot, "grab_game", side_effect=frames)
        for func in ("_wait", "park_mouse", "_deselect_card", "click"):
            self.replace(bot, func)
        return bot._try_combat_potion(None, frame, cards, 3, foes, 40, 80, 0)

    def test_potion_throw_rechecks_focus_and_hits_body(self):
        self.assertTrue(self._throw_case())
        self.assertEqual([c.args for c in bot.click.call_args_list],
                         [(370, 79, "药水菜单·火焰药水"), (370, 186, "投掷·火焰药水"),
                          (957, 470, "药水投掷目标")])

    def test_potion_throw_waits_for_closed_menu(self):
        with self.assertRaisesRegex(bot.InputPaused, "菜单尚未关闭"):
            self._throw_case(stuck=True)
        self.assertEqual(bot.click.call_count, 2)
        bot._screen_text.assert_not_called()

    def test_potion_throw_cancel_if_target_changed(self):
        with self.assertRaisesRegex(bot.InputPaused, "原投掷目标"):
            self._throw_case(fresh_hp="10/40")
        bot._deselect_card.assert_called_once()
        self.assertEqual(bot.click.call_count, 2)

    def test_potion_throw_no_repeat_when_still_full(self):
        with self.assertRaisesRegex(bot.InputPaused, "空槽"):
            self._throw_case(consumed=False)
        self.assertEqual(bot.click.call_count, 3)

    def test_potion_explosive_never_clicks_enemy(self):
        self.assertTrue(self._throw_case("爆炸药水"))
        self.assertEqual(bot.click.call_count, 2)
        bot._screen_text.assert_not_called()

    def test_potion_uses_third_slot_once_and_requires_empty_slot(self):
        full = self.potion_frame([True]*3)
        after = self.potion_frame([True, True, False])
        cards = [dict(type="攻击", name="打击", cost=1)]
        foe = dict(cx=815, cy=446, hp="73/80")
        self.replace(bot, "_frame_origin", return_value=(10, 20))
        self.replace(bot, "_enemy_intents", return_value=(1, 21, 0))
        self.replace(bot, "_hover_potion_name", side_effect=["无色药水", "能力药水", "鲜血药水"]*2)
        self.replace(bot, "_turn_state", return_value=((1100, 600), False, .95))
        self.replace(bot, "_potion_button", return_value=("饮用", 436, 166))
        self.replace(bot, "grab_game", side_effect=[full, full, full, after]+[full]*4)
        self.replace(bot, "_wait")
        self.replace(bot, "park_mouse")
        click = self.replace(bot, "click")
        self.assertTrue(bot._try_combat_potion(None, full, cards, 3, [foe], 11, 80, 0))
        self.assertEqual([c.args for c in click.call_args_list],
                         [(446, 79, "药水菜单·鲜血药水"), (446, 186, "饮用·鲜血药水")])
        click.reset_mock()
        with self.assertRaisesRegex(bot.InputPaused, "空槽"):
            bot._try_combat_potion(None, full, cards, 3, [foe], 11, 80, 0)
        self.assertEqual(click.call_count, 2)

    def test_potion_does_not_drink_on_estimated_attack_or_unknown_name(self):
        frame = self.potion_frame([True, False, False])
        args = (None, frame, [dict(type="攻击", name="打击", cost=1)], 3,
                [dict(cx=815, cy=446, hp="73/80")], 80, 80, 0)
        self.replace(bot, "_enemy_intents", side_effect=[(2, 0, 2), (1, 21, 0)])
        hover = self.replace(bot, "_hover_potion_name", return_value="不明药水")
        self.replace(bot, "park_mouse")
        click = self.replace(bot, "click")
        self.assertFalse(bot._try_combat_potion(*args))
        hover.assert_not_called()
        self.assertFalse(bot._try_combat_potion(*args))
        hover.assert_called_once()
        click.assert_not_called()

    def test_potion_rechecks_hand_and_target(self):
        potion = self.replace(bot, "_try_combat_potion", return_value=True)
        strike = dict(name="打击", type="攻击", cost=1, cx=470, cy=600)
        old, new = dict(cx=695, cy=460, hp="15/23"), dict(cx=920, cy=465, hp="26/26")
        data = self.combat([([strike], 3, [old, new]), ([dict(strike, cx=600)], 3, [new]),
                            ([], 2, [new])])
        potion.assert_called_once()
        self.assertEqual(data["attempts"], 1)
        self.assertEqual(bot.play_card.call_args.args[:2], ((600, 600), (920, 465)))

    def test_status_cards_are_not_attacks(self):
        names = ["晕眩", "眩晕", "晕咳", "伤口", "虚空", "灼伤", "悔恨", "黏液"]
        cards = vision._best_cards([dict(text=t, cx=230+i*96, cy=590)
                                    for i, t in enumerate(names)], 1280, 720)
        self.assertEqual(len(cards), len(names))
        self.assertEqual([c["name"] for c in cards if bot._playable(c, 1)], ["黏液"])
        self.assertFalse(any(bot._playable(c, 0) for c in cards))
        self.assertEqual(bot._target_plan(cards[-1])[0], None)
        data = self.combat([(cards, 1, []), (cards[:-1], 0, [])])
        self.assertEqual(data["attempts"], 1)
        bot.play_card.assert_called_once()
        self.assertEqual(bot.play_card.call_args.args[1], bot.player_target())

    def test_real_hand_labels_and_energy(self):
        names = ["肩无视", "笃肩无视+", "耸肩无视", "无惧疼痛", "完美打击", "双重打击"]
        cards = vision._best_cards([dict(text=t, cx=250+i*120, cy=590)
                                    for i, t in enumerate(names)], 1280, 720)
        self.assertEqual([c["type"] for c in cards], ["技能"]*3 + ["能力", "攻击", "攻击"])
        self.assertEqual([bot._CARD_BLOCK[c["name"]] for c in cards[:3]], [8, 11, 8])
        self.assertEqual([c["cost"] for c in cards], [1, 1, 1, 1, 2, 1])
        self.assertFalse(bot._playable(cards[4], 1))
        self.assertEqual(bot._CARD_DAMAGE[cards[5]["name"]], 10)
        self.assertTrue(all(bot._target_plan(c)[0] is None for c in cards[:4]))
        slime = dict(name="黏液", type="状态", cost=1)
        self.assertIs(bot._choose_order([slime, cards[0]], [], energy=1)[0], cards[0])

    def test_unknown_text_needs_a_type(self):
        title = dict(text="未知文字", cx=510, cy=590)
        self.assertEqual(vision._best_cards([title], 1280, 720), [])
        banner = dict(text="技能", cx=510, cy=677)
        self.assertEqual(vision._extract_cards_by_name([title, banner], 1280, 720)[0]["type"], "技能")

    def test_missing_reward_banners(self):
        items = [dict(text="选择一张牌", cx=640, cy=209),
                 dict(text="跳过", cx=643, cy=624)]
        self.replace(bot, "_screen_text", return_value=items)
        self.replace(bot, "_wait")
        self.replace(bot, "_frame_origin", return_value=(11, 21))
        click = self.replace(bot, "click")
        for names, target_x in [(("黑暗之拥", "完美打击", "头枪"), 642),
                                (("御血术", "重刃", "双重打击"), 870)]:
            items[2:] = [dict(text=t, cx=x, cy=345) for t, x in zip(names, (416, 642, 870))]
            self.assertTrue(bot._claim_rewards(None, self.image))
            self.assertEqual(click.call_args.args[0], target_x + 11)
            self.assertTrue(380 < click.call_args.args[1] < 545)
            self.assertEqual(click.call_args.args[2], "选卡")
        self.assertEqual(click.call_count, 2)

    def test_reward_body_slam_instead_of_reopening_picker(self):
        items = [dict(text="选择一张牌", cx=642, cy=209), dict(text="跳过", cx=644, cy=624),
                 dict(text="全身撞击", cx=417, cy=344), dict(text="头枪", cx=644, cy=346),
                 dict(text="战吼", cx=870, cy=346)]
        self.replace(bot, "_screen_text", return_value=items)
        self.replace(bot, "_frame_origin", return_value=(1042, 472))
        self.replace(bot, "_wait")
        click = self.replace(bot, "click")
        self.assertTrue(bot._claim_rewards(None, self.image))
        click.assert_called_once()
        x, y, label = click.call_args.args
        self.assertEqual(label, "选卡")
        self.assertTrue(1400 < x < 1520 and 845 < y < 976)
        self.assertEqual(vision._base_cost("全身撞击+"), 0)

    def test_reward_card_frames_require_alignment_and_title(self):
        self.replace(cv2, "imwrite", return_value=True)
        labels = [dict(text="选择一张牌", cx=642, cy=209), dict(text="跳过", cx=644, cy=624)]
        items = labels + [dict(text="重刃", cx=643, cy=345)]
        self.replace(bot, "_frame_origin", return_value=(0, 0))
        self.replace(bot, "_screen_text", return_value=items)
        self.replace(bot, "_wait")
        click = self.replace(bot, "click")
        crop = self.replace(vision, "_ocr_crop", return_value=[])
        for x in (416, 643, 870):
            cv2.rectangle(self.image, (x-73, 367), (x+73, 535), (50, 48, 163), 5)
        for w, h in ((1280, 720), (960, 540)):
            scaled = [dict(t, cx=t["cx"]*w/1280, cy=t["cy"]*h/720) for t in items]
            bot._screen_text.return_value = scaled
            self.assertTrue(bot._claim_rewards(None, cv2.resize(self.image, (w, h))))
            x, y, label = click.call_args.args
            self.assertEqual(label, "选卡")
            self.assertTrue(.48*w < x < .52*w and .52*h < y < .7*h)
        self.assertEqual(click.call_count, 2)
        crop.return_value = [dict(text="顺劈斩", cx=416, cy=346)]
        bot._screen_text.return_value = items
        bot._claim_rewards(None, self.image)
        self.assertEqual(click.call_args.args[0], 416)
        click.reset_mock()
        self.image[356:551, 790:950] = 0
        self.image[356:551, 300:500] = 0
        bot._claim_rewards(None, self.image)
        click.assert_not_called()
        self.assertEqual(crop.call_count, 3)

    def test_reward_last_attempt_checks_before_skip(self):
        items = [dict(text="选择一张牌", cx=642, cy=209), dict(text="跳过", cx=644, cy=624),
                 dict(text="顺劈斩", cx=416, cy=346), dict(text="头槌", cx=643, cy=346)]
        self.replace(bot, "_screen_text", return_value=items)
        self.replace(bot, "_frame_origin", return_value=(0, 0))
        self.replace(bot, "_card_pick_failures", new=4)
        self.replace(bot, "_wait")
        self.replace(cv2, "imwrite", return_value=True)
        click = self.replace(bot, "click")
        bot._claim_rewards(None, self.image)
        self.assertEqual(click.call_args.args[2], "选卡")
        with self.assertRaises(bot.InputPaused):
            bot._claim_rewards(None, self.image)
        click.assert_called_once()

    def test_skipped_card_cannot_click_skip_all(self):
        items = [dict(text="太好了！", cx=640, cy=205),
                 dict(text="将一张卡牌加入你的牌组中", cx=643, cy=317),
                 dict(text="跳过奖励", cx=1116, cy=540)]
        self.replace(bot, "_screen_text", return_value=items)
        self.replace(bot, "_card_skip_stage", new="picker")
        click = self.replace(bot, "click")
        with self.assertRaises(bot.InputPaused):
            bot._claim_rewards(None, self.image)
        click.assert_not_called()

    def test_skipped_card_does_not_reopen_or_discard_other_rewards(self):
        items = [dict(text="选择一张牌", cx=640, cy=209), dict(text="跳过", cx=643, cy=624)]
        self.replace(bot, "_screen_text", return_value=items)
        self.replace(bot, "_wait")
        self.replace(bot, "_frame_origin", return_value=(0, 0))
        self.replace(cv2, "imwrite", return_value=True)
        click = self.replace(bot, "click")
        for _ in range(5):
            bot._claim_rewards(None, self.image)
        click.assert_called_once_with(643, 624, "跳过选卡")
        items[:] = [dict(text="好东西！", cx=640, cy=207),
                    dict(text="将一张卡牌加入你的牌组中", cx=570, cy=318),
                    dict(text="跳过奖励", cx=1116, cy=545),
                    dict(text="15金币", cx=580, cy=382)]
        bot._claim_rewards(None, self.image)
        self.assertEqual(click.call_args.args[:2], (580, 382))
        items.pop()
        items[-1]["text"] = "跳过卡牌"
        bot._claim_rewards(None, self.image)
        self.assertEqual(click.call_args.args[:2], (1116, 545))
        self.assertEqual(click.call_count, 3)
        with self.assertRaises(bot.InputPaused):
            bot._claim_rewards(None, self.image)
        self.assertEqual(click.call_count, 3)
        items[:] = [dict(text="前进", cx=1115, cy=545)]
        bot._claim_rewards(None, self.image)
        items[:] = [dict(text="好东西！", cx=640, cy=207),
                    dict(text="将一张卡牌加入你的牌组中", cx=570, cy=318)]
        bot._claim_rewards(None, self.image)
        self.assertEqual(click.call_args.args[:2], (570, 318))

    def test_visible_center_skip_only_after_retry(self):
        items = [dict(text="选择一张牌", cx=640, cy=209),
                 dict(text="跳过", cx=643, cy=624)]
        self.replace(bot, "_screen_text", return_value=items)
        self.replace(bot, "_wait")
        self.replace(bot, "_frame_origin", return_value=(0, 0))
        self.replace(cv2, "imwrite", return_value=True)
        click = self.replace(bot, "click")
        for _ in range(4):
            self.assertTrue(bot._claim_rewards(None, self.image))
        click.assert_not_called()
        self.assertTrue(bot._claim_rewards(None, self.image))
        click.assert_called_once_with(643, 624, "跳过选卡")
        with self.assertRaises(bot.InputPaused):
            bot._claim_rewards(None, self.image)
        self.assertEqual(click.call_count, 1)

    def test_non_reward_selection(self):
        items = [dict(text="选择一张牌升级。", cx=641, cy=693),
                 dict(text="技能", cx=463, cy=413), dict(text="攻击", cx=809, cy=413)]
        self.replace(bot, "_card_pick_until", new=float("inf"))
        self.replace(bot, "_screen_text", return_value=items)
        self.replace(bot, "_wait")
        click = self.replace(bot, "click")
        for prompt in ("选择一张牌升级。", "确认你的选择", "选择一张牌消耗。"):
            items[0]["text"] = prompt
            self.assertFalse(bot._claim_rewards(None, self.image))
        click.assert_not_called()

    def test_defeat_before_statistics(self):
        items = [dict(text="失败！"), dict(text="高塔又吞噬了一条生命"), dict(text="继续")]
        self.assertTrue(bot._is_defeat(items))
        self.assertFalse(bot._is_defeat(items[::2]))

    def test_defeat_alternate_banner_requires_zero_hp_and_continue(self):
        items = [dict(text="坏 灭"), dict(text="￥0/80"), dict(text="继续")]
        self.assertTrue(bot._is_defeat(items))
        self.assertFalse(bot._is_defeat(items[1:]))
        self.assertFalse(bot._is_defeat(items[:2]))
        for text in ("10/80", "00/00", "0/0", "0/3", "0/能量", "大意了。"):
            items[1]["text"] = text
            self.assertFalse(bot._is_defeat(items))

    def test_map_one_retry_only_on_same_path(self):
        self.replace(bot, "_screen_text", return_value=[dict(text="图例", cx=1100, cy=200)])
        self.replace(bot, "_map_frames", return_value=[self.image]*8)
        self.replace(bot, "_frame_origin", return_value=(0, 0))
        self.replace(bot, "_wait")
        clock = self.replace(bot.time, "monotonic", return_value=50.)
        candidates = self.replace(bot, "map_targets", return_value=[(560, 532), (708, 526)])
        click = self.replace(bot, "click")
        self.assertTrue(bot.run_out_of_combat(None, self.image))
        self.assertFalse(bot.run_out_of_combat(None, self.image))
        clock.return_value += 4
        candidates.return_value.reverse()
        self.assertTrue(bot.run_out_of_combat(None, self.image))
        clock.return_value += 4
        self.assertFalse(bot.run_out_of_combat(None, self.image))
        self.assertEqual([c.args[:2] for c in click.call_args_list], [(560, 532)] * 2)

    def test_map_recheck_focus_after_hover(self):
        self.replace(bot, "_wait")
        self.replace(bot, "_require_input", side_effect=[None, bot.InputPaused("失焦")])
        move = self.replace(bot.pyautogui, "moveTo")
        click = self.replace(bot.pyautogui, "click")
        with self.assertRaises(bot.InputPaused):
            bot.click(500, 340, hover=True)
        move.assert_called_once()
        click.assert_not_called()

    def test_upgrade_confirm_requires_matching_selection(self):
        items = [dict(text="张牌升级。", cx=661, cy=693),
                 dict(text="打击", cx=289, cy=194), dict(text="防御", cx=290, cy=431),
                 dict(text="痛击", cx=997, cy=431), dict(text="重锤", cx=820, cy=667)]
        self.replace(bot, "_pending_upgrade", new=None)
        self.replace(bot, "_screen_text", return_value=items)
        self.replace(bot, "_wait")
        self.replace(bot, "_frame_origin", return_value=(0, 0))
        click = self.replace(bot, "click")
        self.assertTrue(bot.run_out_of_combat(None, self.image))
        self.assertEqual(click.call_args.args[0], 997)
        self.assertTrue(bot.run_out_of_combat(None, self.image))
        click.assert_called_once()
        items[:] = [dict(text="确认你的选择", cx=643, cy=693),
                    dict(text="取消", cx=82, cy=634), dict(text="确认", cx=1202, cy=634),
                    dict(text="痛击", cx=465, cy=281), dict(text="痛击+", cx=809, cy=281)]
        self.assertTrue(bot.run_out_of_combat(None, self.image))
        self.assertEqual(click.call_args.args[:2], (1202, 634))
        self.assertIsNone(bot._pending_upgrade)
        with self.assertRaises(bot.InputPaused):
            bot.run_out_of_combat(None, self.image)
        self.assertEqual(click.call_count, 2)

    def test_upgrade_mismatch_or_expiry_does_not_click(self):
        self.replace(bot, "_pending_upgrade", new=None)
        items = [dict(text="确认你的选择", cx=643, cy=693),
                 dict(text="取消", cx=82, cy=634), dict(text="确认", cx=1202, cy=634),
                 dict(text="防御", cx=465, cy=281), dict(text="防御+", cx=809, cy=281)]
        self.replace(bot, "_screen_text", return_value=items)
        self.replace(bot, "_wait")
        click = self.replace(bot, "click")
        for pending in [("痛击", float("inf")), ("防御", 0), None]:
            bot._pending_upgrade = pending
            with self.assertRaises(bot.InputPaused):
                bot.run_out_of_combat(None, self.image)
        click.assert_not_called()

    def test_hemokinesis_low_health(self):
        attack = dict(name="御血术", type="攻击", cost=1)
        for hp in (None, 2, 1):
            self.assertFalse(bot._choose_order([attack], [], hp=hp, energy=1))

    def test_hemokinesis_checks_health_again_after_first_play(self):
        first = dict(name="御血术", type="攻击", cx=460, cy=600, cost=1)
        second = dict(first, cx=620)
        hp = self.replace(vision, "last_player_hp", return_value=(2, 80))
        data = self.combat([([first, second], 2, []), ([second], 1, []), ([], 0, [])], threat=9)
        hp.assert_called_once_with(self.image)
        self.assertEqual(data["attempts"], 1)

    def test_banner_cost_and_title_only(self):
        cards = vision._extract_cards([
            dict(text="完美打击", cx=400, cy=522, y1=539),
            dict(text="攻击", cx=400, cy=614, y0=601)], 1280, 720)
        self.assertFalse(bot._playable(cards[0], 1))
        cards = vision._best_cards([dict(text="旋风斩", cx=410, cy=600),
                                    dict(text="重振精神", cx=606, cy=600)], 1280, 720)
        self.assertEqual([c["type"] for c in cards], ["攻击", "技能"])

    def test_lethal_requires_damage_through_block(self):
        strike = dict(name="打击", type="攻击", cost=1)
        defend = dict(name="防御", type="技能", cost=1)
        foe = dict(cx=800, cy=440, hp="6/44")
        for block, expected in [(0, strike), (5, defend), (None, defend)]:
            with self.subTest(block=block):
                order = bot._choose_order([strike, defend], [dict(foe, block=block)],
                                          threat=9, hp=5, energy=1)
                self.assertIs(order[0], expected)
        # 两次攻击只扣一次格挡。
        self.assertTrue(bot._attack_plan([strike, strike], [dict(foe, block=6)], 2)[1])
        self.assertFalse(bot._attack_plan([strike, strike], [dict(foe, block=7)], 2)[1])

    def test_multi_enemy_block_and_focus(self):
        foes = [dict(cx=700, cy=450, hp="4/10", block=6),
                dict(cx=960, cy=450, hp="6/14", block=0)]
        self.assertEqual(bot._pick_focus_target(foes), (960, 450, 6))
        cleave = dict(name="顺劈斩", type="攻击", cost=1)
        defend = dict(name="防御", type="技能", cost=1)
        self.assertFalse(bot._attack_plan([cleave], foes, 1)[1])
        self.assertIs(bot._choose_order([cleave, defend], foes, threat=10, hp=8, energy=1)[0],
                      defend)
        foes[0]["block"] = 4
        self.assertTrue(bot._attack_plan([cleave], foes, 1)[1])

    def test_shield_in_frame_changes_action(self):
        hand = [dict(name="打击", type="攻击", cx=410, cy=605, cost=1),
                dict(name="防御", type="技能", cx=600, cy=605, cost=1)]
        foes = [dict(cx=963, cy=482, hp="6/44")]
        self.image[526:555, 853:881] = (183, 173, 110)
        self.image[534:545, 864:870] = 255
        self.replace(vision, "ocr_all", return_value=[dict(text="66")])
        self.assertEqual(bot._combat_blocks(self.image, foes), (None, [6]))
        self.combat([(hand, 1, foes), ([], 0, foes)], threat=50)
        self.assertEqual(bot.play_card.call_args.args, ((600, 605), bot.player_target()))
        self.assertNotIn("block", foes[0])

    def test_vulnerable_requires_heart_under_matching_bar(self):
        foes = [dict(cx=700, cy=460), dict(cx=963, cy=501)]
        pink = (124, 101, 208)
        self.image[532:552, 650:672] = pink  # 纯色矩形
        self.image[495:515, 896:918] = pink  # 敌人身体
        self.assertEqual(bot._vulnerable_targets(self.image, foes), [False, False])
        points = [(891, 575), (897, 572), (900, 581), (905, 572), (912, 575),
                  (910, 584), (902, 591), (892, 584)]
        cv2.fillPoly(self.image, [np.array(points, np.int32)], pink)
        self.assertEqual(bot._vulnerable_targets(self.image, foes), [False, True])
        resized = cv2.resize(self.image, (960, 540))
        scaled = [dict(cx=round(e["cx"]*.75), cy=round(e["cy"]*.75)) for e in foes]
        self.assertEqual(bot._vulnerable_targets(resized, scaled), [False, True])

    def test_vulnerable_damage_rounds_each_hit_and_checks_each_target(self):
        twin = dict(name="双重打击", type="攻击", cost=1)
        cleave = dict(name="顺劈", type="攻击", cost=1)
        foe = dict(cx=700, cy=450, hp="14/44", vulnerable=True)
        self.assertTrue(bot._attack_plan([twin], [foe], 1)[1])
        self.assertFalse(bot._attack_plan([twin], [dict(foe, block=1)], 1)[1])
        foes = [dict(foe, hp="12/44"), dict(foe, cx=940, hp="9/44", vulnerable=False)]
        self.assertFalse(bot._attack_plan([cleave], foes, 1)[1])
        foes[1]["hp"] = "8/44"
        self.assertTrue(bot._attack_plan([cleave], foes, 1)[1])

    def test_short_fight_vs_demon_form(self):
        strike = dict(name="打击", type="攻击", cost=1)
        pommel = dict(name="剑柄打击", type="攻击", cost=1)
        power = dict(name="恶魔形态", type="能力", cost=3)
        defend = dict(name="防御", type="技能", cost=1)
        hand = [strike, power, pommel, strike.copy(), defend]
        foe = dict(cx=963, cy=501, hp="64/64", vulnerable=True)
        self.assertIs(bot._choose_order(hand, [foe], hp=42, energy=3)[0], pommel)
        self.assertIs(bot._choose_order(hand, [foe], threat=13, hp=10, energy=3)[0], defend)
        boss = dict(foe, hp="240/240")
        self.assertIs(bot._choose_order(hand, [boss], hp=42, energy=3)[0], power)

    def test_unknown_shield_and_player_shield(self):
        foes = [dict(cx=963, cy=482, hp="6/44")]
        self.image[526:555, 853:881] = (183, 173, 110)
        self.image[500:529, 221:249] = (183, 173, 110)
        self.image[509:520, 232:238] = 255
        ocr = self.replace(vision, "ocr_all", return_value=[dict(text="55")])
        self.assertEqual(bot._combat_blocks(self.image, foes), (5, [None]))
        ocr.return_value = [dict(text="56")]
        self.assertEqual(bot._combat_blocks(self.image, foes), (None, [None]))

    def test_sword_digits_and_fallback(self):
        self.replace(bot, "_last_hp_seen", new=None)
        self.replace(vision, "last_player_hp", return_value=(50, 80))
        self.image[381:412, 947:978] = (55, 70, 240)
        self.image[405:417, 945:951] = 255
        self.image[405:417, 955:963] = 255
        ocr = self.replace(vision, "ocr_all", return_value=[dict(text="1313")])
        foes = [dict(cx=963, cy=482, hp="6/44")]
        self.assertEqual(bot._read_battle_context(self.image, foes)[:2], (1, 13))
        ocr.return_value = [dict(text="1318")]
        self.assertEqual(bot._read_battle_context(self.image, foes)[:2], (1, 9))
        self.image[381:412, 647:678] = (55, 70, 240)
        foes.append(dict(cx=663, cy=482, hp="17/30"))
        ocr.return_value = [dict(text="1313")]
        self.assertEqual(bot._read_battle_context(self.image, foes)[:2], (2, 22))

    def test_small_sword_missing_number_still_threatens(self):
        patch = self.image[:170, :160]
        cv2.line(patch, (68, 60), (91, 83), (55, 70, 240), 4)
        self.assertEqual(bot._attack_intent(patch), (True, None))
        self.assertEqual(bot._attack_intent(np.zeros_like(patch)), (False, None))

    def test_turn_banner_covers_intent(self):
        self.image[370:395, 548:732] = (50, 196, 245)
        self.assertTrue(bot._turn_banner_visible(self.image))
        self.replace(bot, "_game_is_foreground", return_value=True)
        self.replace(bot, "_wait")
        self.replace(bot, "park_mouse")
        self.replace(bot, "grab_game", return_value=self.image)
        self.replace(bot, "_turn_state", return_value=((1100, 600), False, .95))
        analyze = self.replace(vision, "analyze")
        play = self.replace(bot, "play_card")
        end = self.replace(bot, "_click_end_turn")
        stats = bot.run_combat(None, (1100, 600), self.image)
        self.assertEqual(stats["attempts"], 0)
        analyze.assert_not_called()
        play.assert_not_called()
        end.assert_not_called()

    def test_chest_click_requires_outline_and_skip_label(self):
        items = [dict(text="跳过宝箱", cx=1116, cy=544)]
        self.replace(bot, "_screen_text", return_value=items)
        self.replace(bot, "_chest_last_click", new=None)
        self.replace(bot, "_loot_empty_rows", new=2)
        self.replace(bot, "_frame_origin", return_value=(10, 20))
        self.replace(bot, "_wait")
        click = self.replace(bot, "click")
        template = self.replace(bot, "find_template", return_value=(True, 1116, 544, .97))
        self.assertFalse(bot.run_out_of_combat(None, self.image))
        template.assert_not_called()
        click.assert_not_called()
        cv2.rectangle(self.image, (797, 455), (929, 547), (230, 211, 180), 5)
        self.assertTrue(bot.run_out_of_combat(None, self.image))
        self.assertEqual(bot._loot_empty_rows, 0)
        self.assertFalse(bot.run_out_of_combat(None, self.image))
        click.assert_called_once_with(873, 521, "打开宝箱", hover=True)

    def test_tall_chest_with_silver_rim(self):
        # 第 9 层的高箱：亮白饰边将蓝色箱盖和箱身隔开。
        cv2.rectangle(self.image, (805, 386), (943, 532), (151, 137, 92), -1)
        cv2.rectangle(self.image, (805, 386), (943, 532), (210, 210, 210), 4)
        cv2.line(self.image, (805, 461), (943, 461), (225, 225, 225), 5)
        self.replace(bot, "_frame_origin", return_value=(60, 40))
        self.replace(bot, "_wait")
        self.replace(bot, "_loot_empty_rows", new=0)
        click = self.replace(bot, "click")
        ocr = self.replace(bot, "_screen_text")
        for scale in (1, .75, 1.5):
            with self.subTest(scale=scale), patch.object(bot, "_chest_last_click", None):
                frame = cv2.resize(self.image, None, fx=scale, fy=scale)
                ocr.return_value = [dict(text="跳过 宝箱", cx=1116*scale, cy=544*scale)]
                self.assertTrue(bot.run_out_of_combat(None, frame))
                x, y, label = click.call_args.args
                self.assertEqual(label, "打开宝箱")
                self.assertAlmostEqual(x, 60+874*scale, delta=2)
                self.assertAlmostEqual(y, 40+459*scale, delta=2)
                self.assertFalse(bot.run_out_of_combat(None, frame))
                click.assert_called_once()
                click.reset_mock()

    def test_chest_rejects_neutral_or_ambiguous_outlines(self):
        self.replace(bot, "_chest_last_click", new=None)
        self.replace(bot, "_screen_text", return_value=[dict(text="跳过宝箱", cx=1116, cy=544)])
        click = self.replace(bot, "click")
        cv2.rectangle(self.image, (680, 405), (790, 525), (220, 220, 220), 5)
        self.assertFalse(bot.run_out_of_combat(None, self.image))
        for left in (680, 825):
            cv2.rectangle(self.image, (left, 405), (left+110, 525), (230, 211, 180), 5)
        self.assertFalse(bot.run_out_of_combat(None, self.image))
        click.assert_not_called()

    def test_gold_chest_requires_grey_body_seam_and_lock(self):
        self.replace(bot, "_wait")
        self.replace(bot, "_frame_origin", return_value=(10, 20))
        self.replace(bot, "_chest_last_click", new=None)
        click = self.replace(bot, "click")
        ocr = self.replace(bot, "_screen_text", return_value=[
            dict(text="跳过宝箱", cx=1116, cy=544)])
        gold = (45, 208, 248)
        cv2.rectangle(self.image, (785, 415), (963, 549), (90, 90, 90), -1)
        cv2.rectangle(self.image, (785, 415), (963, 549), gold, 5)
        self.assertFalse(bot.run_out_of_combat(None, self.image))
        cv2.line(self.image, (785, 486), (963, 486), gold, 5)
        self.assertFalse(bot.run_out_of_combat(None, self.image))
        cv2.fillConvexPoly(self.image, np.array([[826,486],[846,467],[866,486],[846,505]]), gold)
        blank = self.image.copy()
        blank[np.all(blank == 90, axis=2)] = 0
        self.assertFalse(bot.run_out_of_combat(None, blank))
        click.assert_not_called()
        for scale in (.75, 1, 1.5):
            with self.subTest(scale=scale), patch.object(bot, "_chest_last_click", None):
                frame = cv2.resize(self.image, None, fx=scale, fy=scale)
                ocr.return_value = [dict(text="跳过宝箱", cx=1116*scale, cy=544*scale)]
                self.assertTrue(bot.run_out_of_combat(None, frame))
                x, y, label = click.call_args.args
                self.assertEqual(label, "打开宝箱")
                self.assertAlmostEqual(x, 10+874*scale, delta=2)
                self.assertAlmostEqual(y, 20+482*scale, delta=2)
                self.assertFalse(bot.run_out_of_combat(None, frame))
                click.assert_called_once()
                click.reset_mock()

    def _relic_panel(self):
        frame = self.image.copy()
        cv2.rectangle(frame, (490, 250), (790, 440), (71, 79, 24), -1)
        for pos in ((646, 293), (565, 380), (726, 382)):
            cv2.circle(frame, pos, 18, (30, 110, 230), -1)
        return frame, dict(text="选择一件遗物", cx=642, cy=216)

    def test_boss_relic_slots_require_triangle_and_green_panel(self):
        frame, title = self._relic_panel()
        for scale in (.75, 1., 1.5):
            scaled = cv2.resize(frame, None, fx=scale, fy=scale)
            slots = bot._boss_relic_slots(scaled, dict(title, cx=642*scale, cy=216*scale))
            np.testing.assert_allclose(slots, np.array(((646, 293), (565, 380), (726, 382)))*scale, atol=2)
        self.assertFalse(bot._boss_relic_slots(frame, None))
        self.assertFalse(bot._boss_relic_slots(cv2.cvtColor(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR), title))
        frame[:, 690:] = (71, 79, 24)
        self.assertFalse(bot._boss_relic_slots(frame, title))

    def _relic_run(self, after, changed=False):
        frame, title = self._relic_panel()
        picker = [title, dict(text="跳过遗物", cx=1116, cy=544)]
        self.replace(bot, "_wait")
        self.replace(bot, "_game_is_foreground", return_value=True)
        self.replace(bot, "find_game_window", return_value=tuple(bot.GAME_REGION))
        self.replace(bot, "_frame_origin", return_value=(70, 40))
        self.replace(bot, "grab_game", return_value=frame)
        self.replace(bot, "_screen_text", side_effect=[picker, picker, [] if changed else picker, *after])
        self.replace(vision, "_ocr_crop", side_effect=AssertionError("不应读取遗物名称"))
        self.replace(bot, "_require_input")
        self.replace(bot, "park_mouse")
        self.replace(bot.pyautogui, "moveTo")
        click = self.replace(bot, "click")
        self.assertTrue(bot.run_out_of_combat(None, frame))
        return click

    def test_boss_relic_random_positions(self):
        for i, (x, y, name) in enumerate(((716, 334, "上方"), (636, 420, "左下"), (796, 422, "右下"))):
            with self.subTest(position=name), patch.object(bot.random, "randrange", return_value=i) as draw:
                click = self._relic_run([[dict(text="图例", cx=1100, cy=237)]])
                draw.assert_called_once_with(3)
                click.assert_called_once_with(x, y, label="首领遗物·随机选择"+name, hover=True)

    def test_boss_relic_no_redraw_while_waiting_for_exit(self):
        draw = self.replace(bot.random, "randrange", return_value=2)
        after = [[dict(text="选择一样遗物", cx=642, cy=216)], [],
                 [dict(text="前进", cx=1116, cy=544)]]
        click = self._relic_run(after)
        draw.assert_called_once_with(3)
        click.assert_called_once_with(796, 422, label="首领遗物·随机选择右下", hover=True)

    def test_boss_relic_rechecks_panel_before_draw(self):
        draw = self.replace(bot.random, "randrange")
        click = self._relic_run([[dict(text="图例", cx=1100, cy=237)]], changed=True)
        draw.assert_not_called()
        click.assert_not_called()

    def test_boss_relic_capture_origin_changed_before_click(self):
        frame, title = self._relic_panel()
        self.replace(bot, "_frame_origin", side_effect=[(30, 40), (30, 77)])
        self.replace(bot, "park_mouse")
        self.replace(bot, "_wait")
        self.replace(bot, "grab_game", return_value=frame)
        click = self.replace(bot, "click")
        with self.assertRaisesRegex(bot.InputPaused, "截图区域改变"):
            bot._pick_boss_relic(None, frame, bot._boss_relic_slots(frame, title))
        click.assert_not_called()

    def test_boss_relic_focus_loss_during_hover_cancels_click(self):
        frame, title = self._relic_panel()
        self.replace(bot, "_wait")
        self.replace(bot, "_require_input", side_effect=[None, bot.InputPaused("失焦")])
        self.replace(bot.pyautogui, "moveTo")
        self.replace(bot, "park_mouse")
        self.replace(bot, "grab_game", return_value=frame)
        self.replace(bot, "_screen_text", return_value=[title])
        click = self.replace(bot.pyautogui, "click")
        with self.assertRaisesRegex(bot.InputPaused, "失焦"):
            bot._pick_boss_relic(None, frame, bot._boss_relic_slots(frame, title))
        click.assert_not_called()

    def test_relic_picker_waits_without_moving_or_clicking(self):
        picker = [dict(text="选择一样遗物", cx=642, cy=216), dict(text="跳过遗物", cx=1116, cy=544)]
        proceed = [dict(text="前进", cx=1116, cy=544)]
        self.replace(bot, "_wait")
        self.replace(bot, "_game_is_foreground", return_value=True)
        self.replace(bot, "find_game_window", return_value=tuple(bot.GAME_REGION))
        grab = self.replace(bot, "grab_game", return_value=self.image)
        ocr = self.replace(bot, "_screen_text")
        self.replace(bot, "find_template", return_value=(True, 1116, 544, .97))
        park = self.replace(bot, "park_mouse")
        move = self.replace(bot.pyautogui, "moveTo")
        click = self.replace(bot, "click")
        for next_page in (proceed, [dict(text="图例", cx=1100, cy=237)]):
            ocr.side_effect = [picker, picker+proceed, [], next_page]
            self.assertTrue(bot.run_out_of_combat(None, self.image))
            self.assertEqual(grab.call_count, 3)
            grab.reset_mock()
        park.assert_not_called()
        move.assert_not_called()
        click.assert_not_called()

    def test_relic_picker_stops_on_timeout_focus_loss_or_escape(self):
        clock = self.replace(bot.time, "monotonic", return_value=0.)
        wait = self.replace(bot, "_wait")
        self.replace(bot, "_game_is_foreground", return_value=False)
        grab = self.replace(bot, "grab_game")
        with self.assertRaisesRegex(bot.InputPaused, "失焦"):
            bot._wait_for_relic_choice(None)
        wait.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            bot._wait_for_relic_choice(None)
        clock.side_effect = [0., 91.]
        with self.assertRaisesRegex(bot.InputPaused, "遗物"):
            bot._wait_for_relic_choice(None)
        grab.assert_not_called()

    def test_chest_relic_after_gold(self):
        items = [dict(text="里面有什么？", cx=636, cy=208),
                 dict(text="跳过遗物", cx=1116, cy=544),
                 dict(text="铜制鳞片", cx=590, cy=318)]
        self.replace(bot, "_frame_origin", return_value=(0, 0))
        self.replace(bot, "_screen_text", return_value=items)
        self.replace(bot, "_loot_empty_rows", new=0)
        self.replace(bot, "_wait")
        click = self.replace(bot, "click")
        self.assertTrue(bot.run_out_of_combat(None, self.image))
        click.assert_called_once_with(590, 318, label="奖励项")
        items.pop()
        for _ in range(2):
            self.assertTrue(bot.run_out_of_combat(None, self.image))
        with self.assertRaises(bot.InputPaused):
            bot.run_out_of_combat(None, self.image)
        click.assert_called_once()

    def test_dealing_rechecks_short_first_hand(self):
        self.replace(bot, "_game_is_foreground", return_value=True)
        self.replace(bot, "_wait")
        self.replace(bot, "park_mouse")
        self.replace(bot, "grab_game", return_value=self.image)
        self.replace(bot, "window_size_ok", return_value=True)
        self.replace(bot, "_turn_state", side_effect=[
            ((1100, 600), False, .95), (None, False, .2)])
        early = [dict(name="打击", type="攻击", cost=1, cx=526, cy=620)]
        ready = [dict(early[0], cx=435), dict(early[0], cx=570), dict(early[0], cx=710)]
        self.replace(vision, "analyze", side_effect=[(early, 3, []), (ready, 3, [])])
        run = self.replace(bot, "_combat_play_by_ocr", return_value={"ocr_failures": 0})
        bot.run_combat(None, (1100, 600), self.image)
        self.assertIs(run.call_args.args[1][1], ready)

    def test_demon_form_energy_and_defense(self):
        for label in ("恶魔形态", "恶广形态", "恶魔形态+"):
            title = dict(text=label, cx=440, cy=600)
            power = vision._best_cards([title], 1280, 720)[0]
            self.assertEqual(power["cost"], 3)
            self.assertFalse(bot._playable(power, 2))
            self.assertTrue(bot._playable(power, 3))
        gem = dict(text="1", cx=375, cy=585)
        self.assertEqual(vision._name_cost([gem], title, 1280, 720), 1)
        defend = dict(name="防御", type="技能", cost=1)
        cards = [power, defend, dict(name="打击", type="攻击", cost=1)]
        self.assertIs(bot._choose_order(cards, [], threat=10, hp=51, hp_max=88, energy=3)[0], defend)
        self.assertIs(bot._choose_order(cards, [], threat=10, hp=51, block_so_far=10,
                                        hp_max=88, energy=3)[0], power)

    def test_three_column_reward_and_unknown_neighbors(self):
        row = [dict(text=t, cx=x, cy=346) for t, x in
               zip(("完美打击", "狂野打击", "闪电房"), (416, 643, 870))]
        self.assertEqual(bot._pick_reward_card(row, [], 1280, 720, True)["cx"], 416)
        self.assertEqual(vision._card_name("闪电房"), "闪电霹雳")
        self.assertEqual(bot._CARD_DAMAGE["闪电霹雳"], 4)
        row[1]["text"], row[2]["text"] = "陌生甲", "陌生乙"
        self.assertIsNone(bot._pick_reward_card(row, [], 1280, 720, False))
        self.assertEqual(bot._pick_reward_card(row, [], 1280, 720, True)["cx"], 416)
        row[1]["cx"] = 510
        self.assertIsNone(bot._pick_reward_card(row, [], 1280, 720, True))

    def test_pulsing_enemy_icon_is_not_a_visited_ring(self):
        # 实测普通敌人图标在 30×29 到 42×41 间变化，旧版在最大时把它当成圆圈。
        for size in (30, 38, 42):
            with self.subTest(size=size):
                self.image[:] = 155
                ink = (30, 24, 16)
                cv2.circle(self.image, (449, 453), 24, ink, 5)
                for i in range(3, 8):
                    cv2.circle(self.image, (449-6*i, 453-9*i), 2, ink, -1)
                x, y = 389 - size//2, 363 - (size-1)//2
                cv2.rectangle(self.image, (x, y), (x+size-1, y+size-2), ink, -1)
                cv2.rectangle(self.image, (x+4, y+4), (x+size-5, y+size-6), (155,)*3, -1)
                cv2.rectangle(self.image, (384, y+3), (393, y+size-6), ink, -1)
                self.assertEqual(map_targets(self.image), [(389, 363)])

    def test_boss_map_needs_dark_path_outside_the_emblem(self):
        self.image[:] = 155
        ink = (25, 20, 15)
        cv2.circle(self.image, (366, 398), 24, ink, 5)
        cv2.circle(self.image, (643, 205), 99, ink, 20)
        cv2.circle(self.image, (643, 205), 56, ink, 9)
        self.assertEqual(map_targets(self.image), [])
        for i in range(3, 16):
            cv2.circle(self.image, (366+i*11, 398-round(i*7.7)), 2, ink, -1)
        self.assertEqual(map_targets(self.image), [(643, 205)])
        self.assertEqual(map_targets(self.image, [self.image]*7), [(643, 205)])
        self.assertEqual(map_targets(cv2.resize(self.image, (960, 540))), [(482, 154)])
        self.image[360:440, 318:400] = 155
        self.assertEqual(map_targets(self.image), [])

    def test_boss_diamond_keeps_short_path_inside_box(self):
        # 第 15 层，营火和菱形外框仅相隔 59px，框外只有两段路。
        ink = (25, 20, 15)
        frame = np.full_like(self.image, 155)
        cv2.circle(frame, (725, 383), 24, ink, 5)
        cv2.circle(frame, (720, 485), 24, ink, 5)
        for y in (416, 426, 438, 449):
            cv2.circle(frame, (726, y), 2, ink, -1)
        shape = np.array([[505, 177], [642, 31], [779, 177], [642, 324]])
        cv2.fillConvexPoly(frame, shape, (84,)*3)
        for x, y in [(708, 348), (701, 333)]:
            cv2.circle(frame, (x, y), 2, ink, -1)
        self.assertFalse(map_targets(frame, [frame]*7))
        for x, y in [(693, 316), (688, 305), (684, 296)]:
            cv2.circle(frame, (x, y), 2, ink, -1)
        self.assertEqual(map_targets(frame, [frame]*7), [(642, 210)])
        frame[325:355, 680:717] = 155
        self.assertFalse(map_targets(frame, [frame]*7))

    def test_map_early_hover_fades_but_last_six_must_be_stable(self):
        ink = (25, 20, 15)
        frames = []
        for i, r in enumerate((24, 23, 20, 16, 13, 16, 19, 22)):
            f = np.full_like(self.image, 155)
            cv2.circle(f, (803, 530), 24, ink, 5)
            cv2.circle(f, (869, 433), r, ink, -1)
            cv2.circle(f, (640, 250), (26, 19)[i] if i < 2 else 10, ink, -1)
            for j in range(3, 8):
                cv2.circle(f, (803+6*j, 530-9*j), 2, ink, -1)
            frames.append(f)
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [(869, 433)])
        self.assertFalse(map_targets(np.roll(frames[-1], 12, axis=0), frames[:-1]))
        for f in frames:
            f[470:499, 810:855] = 155
        self.assertFalse(map_targets(frames[-1], frames[:-1]))

    def test_boss_shrink_does_not_look_like_map_scrolling(self):
        frames = []
        ink = (25, 20, 15)
        for r in (102, 105, 110, 104, 95, 89, 82, 77):
            f = np.full_like(self.image, 155)
            cv2.circle(f, (879, 390), 24, ink, 5)
            cv2.circle(f, (808, 499), 24, ink, 5)
            cv2.circle(f, (643, 205), r, ink, 16)
            cv2.circle(f, (643, 205), r//2, ink, 7)
            for i in range(3, 9):
                cv2.circle(f, (879-i*7, 390+i*11), 2, ink, -1)
            frames.append(f)
        self.assertEqual(map_targets(frames[-1], frames[:-1]), [])
        for frame in frames:
            for i in range(3, 16):
                cv2.circle(frame, (879-i*9, 390-i*7), 2, ink, -1)
        targets = map_targets(frames[-1], frames[:-1])
        self.assertEqual(len(targets), 1)
        self.assertAlmostEqual(targets[0][0], 643, delta=4)
        self.assertAlmostEqual(targets[0][1], 205, delta=8)
        moved = np.roll(frames[-1], 24, axis=0)
        self.assertEqual(map_targets(moved, frames[:-1]), [])

    def test_only_count_real_end_of_battle(self):
        for label in ["死亡", "选择一张牌", "选择一张牌消耗", "敌人死亡", "图例"]:
            self.assertFalse(bot._battle_ended([dict(text=label)]))
        for label in ["战斗胜利！", "太 好 了！", "跳过奖励", "将一张卡牌加入你的牌组中"]:
            self.assertTrue(bot._battle_ended([dict(text=label)]))
        self.assertTrue(bot._battle_ended([dict(text="选择一张牌"), dict(text="跳过")]))

    def test_phase_timing_does_not_change_total(self):
        self.replace(bot, "_phase_started", new=None)
        self.replace(bot, "_phase_totals", new={})
        self.replace(bot, "_battle_start", new=10.)
        self.replace(bot, "_pending_stats", new={"attempts": 1})
        self.replace(bot, "_last_hp_seen", new=None)
        self.replace(bot.time, "monotonic", side_effect=[10., 11., 12., 14., 16., 19., 19.])
        save = self.replace(bot, "_save_stats")
        for step in ("read", "play", "settle", "read", "turn_wait"):
            bot._phase(step)
        bot._flush_stats()
        data = save.call_args.args[0]
        self.assertEqual(data["phase_seconds"], {"read": 3., "play": 1., "settle": 2., "turn_wait": 3.})
        self.assertEqual(sum(data["phase_seconds"].values()), data["duration_seconds"])
        self.assertFalse(bot._phase_totals)
        self.assertIsNone(bot._phase_started)

    def test_drag_releases_on_focus_loss(self):
        self.replace(bot, "_wait")
        self.replace(bot, "_require_input", side_effect=[None, None, None, bot.InputPaused("失焦")])
        self.replace(bot.pyautogui, "moveTo")
        press = self.replace(bot.pyautogui, "mouseDown")
        release = self.replace(bot.ctypes.windll.user32, "mouse_event")
        with self.assertRaises(bot.InputPaused):
            bot.play_card((500, 620), (810, 450))
        press.assert_called_once()
        release.assert_called_once_with(4, 0, 0, 0, 0)

    def test_aiming_arrow_requires_head_and_feathers(self):
        cv2.rectangle(self.image, (612, 180), (674, 250), (149,)*3, -1)
        self.assertFalse(bot._targeting_arrow(self.image))
        for y in range(274, 480, 34):
            cv2.circle(self.image, (643, y), 10, (189,)*3, -1)
        self.assertTrue(bot._targeting_arrow(self.image))
        self.assertTrue(bot._targeting_arrow(cv2.resize(self.image, (960, 540))))
        self.image[:253] = 0
        self.assertFalse(bot._targeting_arrow(self.image))

    def test_aiming_cancels_and_rechecks_before_retry(self):
        self.replace(bot, "GAME_REGION", new=(0, 0, 1280, 720))
        hand = [dict(name="打击", type="攻击", cost=1, cx=500, cy=605)]
        foes = [dict(cx=810, cy=465, hp="11/11")]
        self.replace(bot, "_targeting_arrow", side_effect=[False, True, False, False])
        stats = self.combat([(hand, 1, foes), (hand, 1, foes), ([], 0, foes)])
        self.assertEqual((stats["attempts"], stats["target_failures"]), (2, 1))
        bot._deselect_card.assert_called_once()
        self.assertEqual(bot.play_card.call_args_list[0].args[1], (810, 487))
        self.assertEqual(bot.play_card.call_args_list[-1].args[1], (810, 480))

    def test_small_target_uses_max_hp_and_scaled_offset(self):
        self.replace(bot, "GAME_REGION", new=(0, 0, 960, 540))
        hand = [dict(name="打击", type="攻击", cost=1, cx=375, cy=454)]
        foes = [dict(cx=520, cy=350, hp="6/40"), dict(cx=680, cy=339, hp="4/13")]
        self.combat([(hand, 1, foes), ([], 0, foes)])
        self.assertEqual(bot.play_card.call_args.args[1], (680, 355))
        self.assertEqual(bot._target_plan(hand[0], foes[0])[0], (0, 0))
        self.assertEqual(bot._target_plan(hand[0], {"hp": "?"})[0], (0, 0))

    def test_cancel_releases_right_button_even_on_stop(self):
        self.replace(bot, "GAME_REGION", new=(0, 0, 1280, 720))
        self.replace(bot, "_require_input")
        self.replace(bot, "_wait", side_effect=[None, KeyboardInterrupt])
        self.replace(bot.pyautogui, "moveTo")
        self.replace(bot.pyautogui, "rightClick")
        down = self.replace(bot.pyautogui, "mouseDown")
        release = self.replace(bot.ctypes.windll.user32, "mouse_event")
        with self.assertRaises(KeyboardInterrupt):
            bot._deselect_card()
        down.assert_called_once_with(640, 252, button="right")
        release.assert_called_once_with(0x0010, 0, 0, 0, 0)

    def test_aiming_stops_on_transition(self):
        self.replace(bot, "_targeting_arrow", side_effect=[False, True])
        hand = [dict(name="打击", type="攻击", cost=1, cx=500, cy=605)]
        stats = self.combat([(hand, 1, [])], turns=[((1100, 600), False, .91),
                           ((1100, 600), False, .91), (None, True, .21)])
        self.assertTrue(stats["lost_turn"])
        bot._deselect_card.assert_called_once()
        bot.play_card.assert_called_once()

    def test_battle(self):
        self.replace(bot, "_last_hp_seen", new=66)
        self.replace(bot, "_battle_start", new=5)
        self.replace(bot, "_pending_stats", new=None)
        self.replace(bot.time, "monotonic", return_value=45)
        save = self.replace(bot, "_save_stats")
        for mode in ("blind", "ocr"):
            bot._accumulate_stats(dict(mode=mode, attempts=2, cards_played=1,
                                       ocr_failures=1, target_failures=0,
                                       energy_used=1, damage_dealt=3))
        bot._flush_stats()
        bot._flush_stats()
        self.assertIsNone(bot._last_hp_seen)
        save.assert_called_once()
        data = save.call_args.args[0]
        self.assertEqual((data["mode"], data["duration_seconds"], data["attempts"]),
                         ("blind", 40, 4))
