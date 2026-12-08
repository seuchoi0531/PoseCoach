"""Windows-oriented, Korean-language live webcam posture assessment app.

Start from project root: python -m prototype.live_app
No browser/server, cloud, or synthetic verdicts are used in webcam mode.
"""
from __future__ import annotations
from prototype.issue_priority import issue_priority, primary_issue
import argparse
import json
import os
import shutil
import sys
import time
import queue
import threading
import subprocess
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

from PIL import Image, ImageTk, ImageDraw, ImageFont

from mapping_engine import list_exercises
from mapping_engine.specs import ROOT as ENGINE_ROOT
from prototype.runtime import OUTPUT_ROOT, ROOT, LiveWorker
from prototype.speech import PHASES

FONT='Malgun Gothic' if sys.platform=='win32' else 'Noto Sans CJK KR'

BG='#0e1420'; PANEL='#182334'; PANEL_2='#1d2a3d'
BORDER='#2c3d51'; FG='#ebf3fa'; MUTED='#95a9bd'; TEAL='#58dbbc'
GOLD='#f4c879'; RED='#ff8e84'; SKY='#8cbbf6'
EX_LABEL={'squat':'스쿼트 · 측면','overhead_press':'오버헤드 프레스','plank':'플랭크 · 측면','idle':'Idle','auto':'자동 분류'}
FEATURE_LABEL={'knee_angle':'무릎 각도','elbow_angle':'팔꿈치 각도','trunk_lean':'몸통 기울기',
               'hip_ankle_height':'골반–발목 상대 높이','hip_angle':'고관절 각도',
               'shoulder_angle':'어깨 각도','body_line_angle':'몸통–다리 각도','hip_line_offset':'골반 기준선 차이','support_offset':'지지 위치 차이',
               'body_horizontal_angle':'수평 기울기','head_heel_angle':'머리–발뒤꿈치 기울기','upper_arm_error':'위팔 수직 편차',
               'elbow_error':'팔꿈치 90도 편차','head_line_offset':'머리 기준선 차이',
               'wrist_width_ratio':'손목 간격 / 어깨 너비','elbow_width_ratio':'팔꿈치 간격 / 어깨 너비','wrist_height_gap':'양쪽 손목 높이 차이','elbow_asymmetry':'양쪽 팔꿈치 각도 차이','trunk_lateral':'좌우 몸통 기울기'}
REASON_LABEL={'MODEL_WARMUP':'동작 분류용 영상 수집 중입니다.', 'CLASSIFYING':'운동 분류가 안정될 때까지 기다립니다.',
              'GEOMETRY_MISMATCH':'분류된 운동과 현재 관절 배치가 일치하지 않습니다.', 'MODEL_STALE':'새 분류 결과를 기다리고 있습니다.',
              'LOW_CONFIDENCE':'분류 신뢰도가 낮아 교정을 보류합니다.', 'IDLE':'Idle · 운동 피드백 대기',
              'MODEL_UNAVAILABLE':'동작 모델을 사용할 수 없습니다.', 'VIEW_STABILIZING':'촬영 방향을 확인하고 있습니다.',
              'FRONT_VIEW_REQUIRED':'프레스는 얼굴과 양팔이 보이는 정면으로 촬영해 주세요.',
              'SQUAT_PATTERN_MISMATCH':'발목 위치 또는 무릎 움직임이 스쿼트 패턴과 맞지 않아 평가를 보류합니다.',
              'PLANK_POSITION_REQUIRED':'어깨부터 발목까지 측면 전신이 보이는 플랭크 자세를 확인합니다.',
              'PRESS_READY_REQUIRED':'팔을 어깨 높이로 접은 프레스 시작 자세에서 잠시 기다려 주세요.',
              'PRESS_POSITION_REQUIRED':'골반 위에 어깨가 놓인 프레스 자세를 확인해 주세요.',
              'MOTION_TIMEOUT':'동작 시간이 초과되어 다시 준비 자세를 확인합니다.',
              'MOTION_TOO_FAST':'동작이 너무 짧아 평가를 보류합니다.',
              'STAND_TO_START':'옆으로 똑바로 서서 잠시 기다려 주세요.',
              'OUT_OF_FRAME':'필요한 관절이 화면 밖에 있습니다. 프레스는 머리 위 손목까지 포함해 주세요.',
              'TOO_SMALL':'몸이 너무 작게 보입니다. 카메라를 가까이 배치해 주세요.',
              'SIDE_VIEW_REQUIRED':'스쿼트·플랭크는 측면으로 촬영해 주세요. 현재 방향은 측면으로 확정되지 않았습니다.',
              'INPUT_GAP':'관절 입력이 끊겨 반복을 취소했습니다. 시작 자세에서 다시 준비해 주세요.',
              'LANDMARK_JUMP':'관절 좌표가 갑자기 튀어 평가를 잠시 보류합니다.',
              'LANDMARK_INVALID':'사람이 감지되지 않았거나 관절 좌표가 유효하지 않습니다.',
              'JOINT_OCCLUDED':'필요한 관절이 가려졌습니다. 팔과 몸이 잘 보이게 위치를 조정해 주세요.',
              'PHASE_FEATURE_MISSING':'이 운동의 주요 관절이 보이지 않습니다.',
              'DEGENERATE_GEOMETRY':'측정 가능한 관절각이 아닙니다.'}


def label(parent,text='',size=11,weight='normal',color=FG,bg=BG,**kw):
    return tk.Label(parent,text=text,font=(FONT,size,weight),fg=color,bg=bg,**kw)


def card(parent,**kw):
    return tk.Frame(parent,bg=PANEL,highlightbackground=BORDER,highlightthickness=1,**kw)


def make_button(parent,text,command,accent=False,**kw):
    return tk.Button(parent,text=text,command=command,font=(FONT,10,'bold'),
        bg=TEAL if accent else PANEL_2,fg=BG if accent else FG,
        activebackground='#8ce7d0' if accent else BORDER,activeforeground=BG if accent else FG,
        relief='flat',bd=0,padx=16,pady=11,cursor='hand2',**kw)


def activate_profile(exercise,files,backup_dir=None):
    """Install reviewed calibration safely. Preserve prior demo profile for rollback."""
    from mapping_engine.train_profile import calibrate
    if not files:raise ValueError('학습할 .npz 파일이 없습니다.')
    if exercise not in list_exercises():raise ValueError('프로필이 없는 운동입니다.')
    now=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output=ENGINE_ROOT/'calibrated'/f'{exercise}_{now}'
    profile,reference=calibrate(exercise,files,approved=True,min_reps=3,output=output)
    config_dst=ENGINE_ROOT/'configs'/f'{exercise}.json'
    ref_dst=ENGINE_ROOT/'references'/f'{exercise}_{now}.json'
    ref_dst.parent.mkdir(parents=True,exist_ok=True)
    new_config=json.loads(profile.read_text(encoding='utf8'))
    new_config['reference']=ref_dst.name
    # Activate one reference and profile atomically after both files are validated.
    tmp_ref=ref_dst.with_suffix('.tmp')
    tmp_cfg=config_dst.with_suffix('.tmp')
    target_backup=Path(backup_dir) if backup_dir else ENGINE_ROOT/'backups'/f'{exercise}_{now}'
    target_backup.mkdir(parents=True,exist_ok=True)
    shutil.copy2(config_dst,target_backup/config_dst.name)
    if ref_dst.exists():shutil.copy2(ref_dst,target_backup/ref_dst.name)
    try:
        tmp_ref.write_text(reference.read_text(encoding='utf8'),encoding='utf8')
        tmp_cfg.write_text(json.dumps(new_config,ensure_ascii=False,indent=2),encoding='utf8')
        os.replace(tmp_ref,ref_dst)
        os.replace(tmp_cfg,config_dst)
    except Exception:
        # A failed activation must not silently leave a mismatched profile/reference.
        shutil.copy2(target_backup/config_dst.name,config_dst)
        raise
    return {'profile':str(config_dst),'reference':str(ref_dst),'backup':str(target_backup),
            'calibration':str(output)}


class App:
    def __init__(self,root,default_video=None):
        self.root=root
        self.root.title('운동 자세 분석')
        self.root.geometry('1360x820')
        self.root.minsize(1120,740)
        self.root.configure(bg=BG)
        self.worker=None
        self.reports=[]
        self.last_state=None
        self.notice_expire=0
        self.notice_priority=0
        self.closing=False
        self.current_video=default_video
        self.exercise_names=list_exercises()
        self.exercise_values=[EX_LABEL.get(k,k) for k in self.exercise_names]
        self.exercise_var=tk.StringVar(value=EX_LABEL.get('squat','squat') if 'squat' in self.exercise_names else self.exercise_values[0])
        self.feedback_mode=tk.StringVar(value='자동 인식')
        self.camera_var=tk.StringVar(value='0')
        self.mirror_var=tk.BooleanVar(value=True)
        self.rotate_var=tk.BooleanVar(value=False)
        self.auto_var=tk.BooleanVar(value=True)
        self.model_map=str(ROOT/'class_map.json')
        self.voice_var=tk.BooleanVar(value=True)
        self.calibration_queue=queue.Queue()
        self.calibrating=False
        self.record_mode=False
        self.session_started=None
        self._photo=None
        self._build()
        self.root.after(60,self._poll)
        self.root.protocol('WM_DELETE_WINDOW',self._close)

    def _build(self):
        header=tk.Frame(self.root,bg=BG,padx=26,pady=18)
        header.pack(fill='x')
        title=tk.Frame(header,bg=BG);title.pack(side='left')
        self.header_state=label(header,'●  연결 대기',11,'bold',MUTED)
        self.header_state.pack(side='right',anchor='n',pady=10)
        tk.Frame(self.root,bg=BORDER,height=1).pack(fill='x')
        content=tk.Frame(self.root,bg=BG,padx=24,pady=18)
        content.pack(fill='both',expand=True)
        left=tk.Frame(content,bg=BG)
        left.pack(side='left',fill='both',expand=True,padx=(0,17))
        right=tk.Frame(content,bg=BG,width=410)
        right.pack(side='right',fill='y')
        right.pack_propagate(False)
        self._build_left(left)
        self._build_right(right)
        footer=tk.Frame(self.root,bg=BG,padx=24,pady=12)
        footer.pack(fill='x')
        label(footer,'영상은 선택한 경우에만 로컬 recordings/에 저장됩니다.',9,color=MUTED).pack(side='right')

    def _build_left(self,parent):
        video_card=card(parent)
        video_card.pack(fill='both',expand=True)
        head=tk.Frame(video_card,bg=PANEL,padx=16,pady=12);head.pack(fill='x')
        label(head,'LIVE CAMERA',12,'bold',FG,PANEL).pack(side='left')
        self.fps_label=label(head,'0.0 FPS   ·   미연결',10,color=MUTED,bg=PANEL)
        self.fps_label.pack(side='right')
        self.video_label=label(video_card,'▶  카메라 시작 버튼을 눌러주세요',17,'bold',MUTED,PANEL_2)
        self.video_label.pack(fill='both',expand=True,padx=10,pady=(0,10))
        config=card(parent)
        config.pack(fill='x',pady=(12,0))
        line=tk.Frame(config,bg=PANEL,padx=14,pady=11);line.pack(fill='x')
        self.mode_select=ttk.Combobox(line,textvariable=self.feedback_mode,values=['자동 인식','프레스 지정'],state='readonly',width=11)
        self.mode_select.pack(side='left',padx=(0,12))
        label(line,'카메라 번호',10,color=MUTED,bg=PANEL).pack(side='left')
        tk.Entry(line,textvariable=self.camera_var,width=4,font=('Consolas',12),
                 bg=PANEL_2,fg=FG,insertbackground=FG,relief='flat',justify='center').pack(side='left',padx=(6,11))
        self.file_btn=make_button(line,'MP4 불러오기',self._choose_video)
        self.file_btn.pack(side='left',padx=(0,5))
        self.camera_btn=make_button(line,'웹캠으로',self._choose_camera)
        self.camera_btn.pack(side='left',padx=(0,5))
        self.mirror_check=tk.Checkbutton(line,text='좌우 반전',variable=self.mirror_var,
            bg=PANEL,fg=FG,selectcolor=PANEL_2,activebackground=PANEL,
            activeforeground=FG,font=(FONT,10))
        self.mirror_check.pack(side='right')
        self.rotate_check=tk.Checkbutton(line,text='입력 180° 회전',variable=self.rotate_var,
            bg=PANEL,fg=FG,selectcolor=PANEL_2,activebackground=PANEL,activeforeground=FG,font=(FONT,10))
        self.rotate_check.pack(side='right')
        self.video_source=label(config,'입력: 웹캠 0',9,color=MUTED,bg=PANEL)
        self.video_source.pack(anchor='w',padx=14,pady=(0,7))
        toolbar=tk.Frame(parent,bg=BG)
        toolbar.pack(fill='x',pady=(12,0))
        self.start_btn=make_button(toolbar,'▶  실시간 분석 시작',self._start,accent=True)
        self.start_btn.pack(side='left',fill='x',expand=True,padx=(0,7))
        self.stop_btn=make_button(toolbar,'■  중지',self._stop)
        self.stop_btn.pack(side='left',padx=(0,7))
        self.record_btn=make_button(toolbar,'●  녹화',self._toggle_record)
        self.record_btn.pack(side='left',padx=(0,7))
        self.export_btn=make_button(toolbar,'결과 저장',self._export)
        self.export_btn.pack(side='left')
        self.stop_btn.configure(state='disabled')
        self.record_btn.configure(state='disabled')
        tools=tk.Frame(parent,bg=BG);tools.pack(fill='x',pady=(12,0))
        self.dataset_btn=make_button(tools,'학습 NPZ 확인',self._inspect_dataset)
        self.dataset_btn.pack(side='right',padx=(8,0))
        self.voice_check=tk.Checkbutton(tools,text='음성 안내',variable=self.voice_var,
                command=self._voice_changed,bg=BG,fg=FG,selectcolor=PANEL_2,
                activebackground=BG,activeforeground=FG,font=(FONT,10))
        self.voice_check.pack(side='right',padx=(8,0))
        config=json.loads((ENGINE_ROOT/'configs/squat.json').read_text(encoding='utf8'))
        self.depth_var=tk.StringVar(value=str(config['rules'][0]['value']))
        self.lean_var=tk.StringVar(value=str(config['rules'][1]['value']))
        limits=tk.Frame(parent,bg=BG);limits.pack(fill='x',pady=(8,0))
        for title,var in [('스쿼트 무릎 상한(°)',self.depth_var),('몸통 기울기 상한(°)',self.lean_var)]:
            label(limits,title,9,color=MUTED).pack(side='left',padx=(0,5))
            tk.Entry(limits,textvariable=var,width=5,bg=PANEL_2,fg=FG,insertbackground=FG).pack(side='left',padx=(0,10))
        self.limits_btn=make_button(limits,'기준 적용',self._save_limits)
        self.limits_btn.pack(side='right')


    def _build_right(self,parent):
        c=card(parent);c.pack(fill='x')
        wrapper=tk.Frame(c,bg=PANEL,padx=17,pady=10);wrapper.pack(fill='x')
        label(wrapper,'현재 자세 분석',13,'bold',FG,PANEL).pack(anchor='w')
        line=tk.Frame(wrapper,bg=PANEL);line.pack(fill='x',pady=(8,0))
        self.rep_number=label(line,'00',35,'bold',TEAL,PANEL)
        self.rep_number.pack(side='left',padx=(0,22))
        info=tk.Frame(line,bg=PANEL);info.pack(side='left',fill='both',expand=True)
        self.rep_caption=label(info,'완료 반복 / 플랭크 유지 시간',9,color=MUTED,bg=PANEL)
        self.rep_caption.pack(anchor='w')
        self.phase_text=label(info,'대기',17,'bold',FG,PANEL)
        self.phase_text.pack(anchor='w',pady=(4,0))
        self.total_text=label(wrapper,'스쿼트 0회 · 프레스 0회',10,color=MUTED,bg=PANEL)
        self.total_text.pack(anchor='w',pady=(5,0))
        self.progress_canvas=tk.Canvas(wrapper,width=375,height=8,bg=PANEL,bd=0,highlightthickness=0)
        self.progress_canvas.pack(fill='x',pady=(9,7))
        self.progress_fill=self.progress_canvas.create_rectangle(0,0,0,8,fill=TEAL,outline='')
        self.metric_text=label(wrapper,'측정값: —',11,color=MUTED,bg=PANEL)
        self.metric_text.pack(anchor='w')
        self.side_text=label(wrapper,'측정 측면: —',10,color=MUTED,bg=PANEL)
        self.side_text.pack(anchor='w',pady=(4,0))
        self.tracking_text=label(wrapper,'입력 상태: 대기',10,color=MUTED,bg=PANEL,wraplength=355,justify='left')
        self.tracking_text.pack(anchor='w',pady=(4,0))
        self.model_text=label(wrapper,'동작 모델 준비 중',9,color=GOLD,bg=PANEL,wraplength=355,justify='left')
        self.model_text.pack(anchor='w',pady=(4,0))
        feed=card(parent);feed.pack(fill='x',pady=(12,0))
        pad=tk.Frame(feed,bg=PANEL,padx=17,pady=10);pad.pack(fill='x')
        label(pad,'실시간 관절 피드백',13,'bold',FG,PANEL).pack(anchor='w')
        self.issue_text=label(pad,'운동을 시작하면 평가 결과가 표시됩니다.',11,color=MUTED,
                              bg=PANEL,wraplength=345,justify='left',height=3,anchor='nw')
        self.issue_text.pack(fill='x',pady=(12,0))
        self.evidence_text=label(pad,'',9,color=MUTED,bg=PANEL,wraplength=345,justify='left',height=2,anchor='nw')
        self.evidence_text.pack(fill='x')
        last=card(parent);last.pack(fill='x',pady=(12,0))
        pad=tk.Frame(last,bg=PANEL,padx=17,pady=9);pad.pack(fill='x')
        label(pad,'최근 운동 결과',13,'bold',FG,PANEL).pack(anchor='w')
        self.dtw_text=label(pad,'완료된 반복이 없습니다.',11,color=MUTED,bg=PANEL,
                            wraplength=345,justify='left',height=2,anchor='nw')
        self.dtw_text.pack(fill='x',pady=(6,0))
        log_card=card(parent);log_card.pack(fill='both',expand=True,pady=(12,0))
        label(log_card,'  이벤트 기록',12,'bold',FG,PANEL).pack(anchor='w',pady=(12,8))
        self.log=scrolledtext.ScrolledText(log_card,bg=PANEL,fg=FG,relief='flat',bd=0,
            font=(FONT,9),wrap='word',height=6,insertbackground=TEAL)
        self.log.pack(fill='both',expand=True,padx=10,pady=(0,10))
        self.log.configure(state='disabled')
        self._log('상시 모델 분류 → 촬영 방향 확인 → 해당 운동 교정. 초기 분류까지 약 60~80프레임이 필요합니다.')

    def _log(self,text):
        self.log.configure(state='normal')
        self.log.insert('end',f'[{datetime.now():%H:%M:%S}]  {text}\n')
        lines=int(self.log.index('end-1c').split('.')[0])
        if lines>250:self.log.delete('1.0','60.0')
        self.log.see('end')
        self.log.configure(state='disabled')

    def _choose_video(self):
        path=filedialog.askopenfilename(title='테스트할 실제 영상 선택',filetypes=[('동영상','*.mp4 *.avi *.mov *.mkv'),('모든 파일','*.*')])
        if path:
            self.current_video=path
            self.mirror_var.set(False)
            self.video_source.configure(text='입력: '+Path(path).name)

    def selected_exercise(self):
        return 'auto'

    def _choose_camera(self):
        self.current_video=None
        self.video_source.configure(text='입력: 웹캠 '+self.camera_var.get())

    def _voice_changed(self):
        if self.worker:self.worker.set_voice(self.voice_var.get())

    def _save_limits(self):
        if self.worker and self.worker.running:return
        try:
            depth=float(self.depth_var.get());lean=float(self.lean_var.get())
            if not 90<=depth<=170 or not 10<=lean<=80:
                raise ValueError('무릎 상한 90~170°, 몸통 상한 10~80° 범위로 입력하세요.')
            path=ENGINE_ROOT/'configs/squat.json'
            config=json.loads(path.read_text(encoding='utf8'))
            config['rules'][0]['value']=depth;config['rules'][1]['value']=lean
            config['threshold_source']='USER_CONFIGURED_EXPERIMENTAL_RULES'
            for rule in config['rules']:rule['threshold_source']='USER_CONFIGURED_EXPERIMENTAL_RULES'
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf8')
            os.replace(tmp,path)
            self._log(f'다음 분석부터 무릎 {depth:g}°, 몸통 {lean:g}° 기준 적용')
        except Exception as exc:messagebox.showerror('기준 설정 오류',str(exc))

    def _start(self):
        if self.calibrating:return
        if self.worker is not None and self.worker.thread and self.worker.thread.is_alive():return
        if self.current_video:source=self.current_video
        else:
            try:source=int(self.camera_var.get().strip())
            except ValueError:
                messagebox.showerror('카메라 번호 오류','카메라 번호는 0, 1, 2처럼 정수여야 합니다.')
                return
            if source<0:
                messagebox.showerror('카메라 번호 오류','카메라 번호는 0 이상이어야 합니다.')
                return
        self.reports=[]
        self.session_started=datetime.now().isoformat()
        self.record_mode=False
        self.issue_text.configure(text='관절 추적을 시작합니다.',fg=MUTED)
        self.dtw_text.configure(text='완료된 반복이 없습니다.')
        try:
            self.worker=LiveWorker(source,exercise=self.selected_exercise(),mirror=self.mirror_var.get(),
                auto_map=self.model_map,voice=self.voice_var.get(),rotate_180=self.rotate_var.get(),
                feedback_mode='overhead_press' if self.feedback_mode.get()=='프레스 지정' else 'auto')
            self.worker.start()
        except Exception as exc:
            messagebox.showerror('시작 실패',str(exc))
            return
        self.start_btn.configure(state='disabled')
        self.stop_btn.configure(state='normal')
        self.record_btn.configure(state='normal')
        self.limits_btn.configure(state='disabled')
        self.file_btn.configure(state='disabled')
        self.camera_btn.configure(state='disabled')
        self.mirror_check.configure(state='disabled')
        self.rotate_check.configure(state='disabled')
        self.mode_select.configure(state='disabled')
        self.dataset_btn.configure(state='disabled')
        self.header_state.configure(text='●  카메라 연결 중',fg=GOLD)
        self._log('실시간 분석 시작 요청 · '+str(source))

    def _stop(self):
        if self.worker:
            self.worker.stop()
            self._log('캡처 종료 요청')
            self.header_state.configure(text='●  종료 중',fg=GOLD)

    def _toggle_record(self):
        if not self.worker or not self.worker.running:return
        self.record_mode=not self.record_mode
        self.worker.set_recording(self.record_mode)
        self.record_btn.configure(text='■  녹화 저장' if self.record_mode else '●  녹화',
                                  fg=RED if self.record_mode else FG)
        if self.record_mode:self._log('정자세 기준/검토용 영상 + 관절 데이터 녹화 시작')

    def _export(self):
        if not self.reports:
            messagebox.showinfo('저장할 결과 없음','반복 동작이 한 번 이상 완료되어야 결과를 저장할 수 있습니다.')
            return
        path=filedialog.asksaveasfilename(defaultextension='.json',initialfile='form_result.json',
                filetypes=[('JSON','*.json')],title='반복별 평가 결과 저장')
        if path:
            payload={'recorded_at':self.session_started,'exercise_initial':self.selected_exercise(),
                     'analysis':'model_routed_feedback_with_view_and_motion_gates','reports':self.reports,
                     'warning':'Unvalidated experimental thresholds; DTW is not correctness percent.'}
            Path(path).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
            self._log('평가 보고서 저장: '+path)

    def _inspect_dataset(self):
        if self.worker and self.worker.running:return
        path=filedialog.askopenfilename(title='학습에 사용한 NPZ 선택',filetypes=[('NPZ','*.npz')])
        if not path:return
        self.dataset_btn.configure(state='disabled');self.start_btn.configure(state='disabled')
        self.calibrating=True
        def work():
            try:
                from prototype.inspect_dataset import inspect_dataset
                out=OUTPUT_ROOT/'dataset_reports'/f'{datetime.now():%Y%m%d_%H%M%S}.json'
                out.parent.mkdir(parents=True,exist_ok=True)
                report=inspect_dataset(path)
                out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
                self.calibration_queue.put(('dataset',str(out)))
            except Exception as exc:self.calibration_queue.put(('error',str(exc)))
        threading.Thread(target=work,daemon=True).start()

    def _poll(self):
        if self.closing:return
        while not self.calibration_queue.empty():
            kind,data=self.calibration_queue.get_nowait()
            self.calibrating=False
            self.start_btn.configure(state='normal')
            self.limits_btn.configure(state='normal')
            self.dataset_btn.configure(state='normal')
            if kind=='dataset':
                self._log('학습 NPZ 분석 보고서 저장: '+data)
                messagebox.showinfo('NPZ 분석 완료','분석 결과: '+data+'\n이 보고서는 기준을 자동 적용하지 않습니다. 파일과 함께 공유해 주세요.')
                continue
            if kind=='error':
                self._log('NPZ 분석 실패: '+str(data))
                messagebox.showerror('NPZ 분석 실패',str(data))
        worker=self.worker
        if worker:
            while True:
                try:event=worker.event_queue.get_nowait()
                except Exception:break
                self._handle_event(event)
            latest=None
            while True:
                try:latest=worker.video_queue.get_nowait()
                except Exception:break
            if latest:self._display_frame(*latest)
        if self.notice_expire and time.monotonic()>self.notice_expire:
            self.notice_expire=0
            if self.last_state and self.last_state['valid'] and self.last_state.get('feedback_scope')!='motion_only':
                self.issue_text.configure(text='현재 새로운 교정 알림이 없습니다.',fg=TEAL)
                self.evidence_text.configure(text='')
        self.root.after(55,self._poll)

    def _handle_event(self,e):
        ty=e['type']
        if ty=='started':
            self._log('카메라 분석 준비 완료 · '+e['source'])
            has_ref=self.worker.engine.reference is not None
            self.dtw_text.configure(text='실측 기준 등록됨 · 반복 완료 후 비교합니다.' if has_ref else '기준 동작 미등록 · 규칙 피드백 사용 중. DTW는 보류됩니다.')
            self.header_state.configure(text='●  실시간 분석 중',fg=TEAL)
        elif ty=='error':
            self._log('오류: '+e['message'])
            self.header_state.configure(text='●  오류',fg=RED)
            messagebox.showerror('실시간 분석 오류',e['message'])
        elif ty=='exercise_changed':
            self.notice_expire=0
            self.notice_priority=0
            self.issue_text.configure(text='운동 전환: '+EX_LABEL.get(e['exercise'],e['exercise']),fg=GOLD)
            self.evidence_text.configure(text='')
            self._log('인식 운동: '+EX_LABEL.get(e['exercise'],e['exercise']))
        elif ty=='motion':
            evt=e['event'];num=e['rep']
            translations={'REP_STARTED':'반복 시작','PEAK_CONFIRMED':'최저/최고점 감지',
                          'REP_COMPLETED':'반복 완료','REP_REJECTED_FORM':'자세 오류로 반복 집계 제외','REPETITION_ABORTED_INPUT_LOSS':'관절 가림으로 반복 폐기',
                          'REPETITION_ABORTED_TIMEOUT':'반복 시간 초과로 취소',
                          'REPETITION_ABORTED_SMALL_MOTION':'움직임이 작아 반복 취소',
                          'REPETITION_ABORTED_TOO_FAST':'반복이 너무 짧아 취소'}
            if evt in translations:self._log(f'{num}회차 · {translations[evt]}')
        elif ty=='issue':
            issue=e['issue'];ev=issue['evidence'];name=FEATURE_LABEL.get(ev['feature'],ev['feature'])
            prefix='플랭크 유지' if issue.get('exercise')=='plank' else f"{e['rep']}회차"
            self._log(f"{prefix} · {issue['code']} · {ev['measured']:.1f} / 기준 {ev['threshold']:.1f}")
            priority=issue_priority(issue)
            if time.monotonic()<self.notice_expire and priority<self.notice_priority:return
            self.notice_priority=priority
            phase=PHASES.get(issue['phase'],issue['phase'])
            side={'left':'왼쪽','right':'오른쪽'}.get(ev['side'],ev['side'])
            self.issue_text.configure(text=f"[{phase} · {side}]\n"+issue['message'],fg=RED)
            unit='°' if ev.get('unit')=='deg' else ' (어깨 너비 비율)' if ev.get('unit')=='shoulder_ratio' else ' (몸통 길이 비율)'
            origin={'TRAINING_REFERENCE_ASSUMED_CORRECT':'학습 통계','TRAINING_REFERENCE_PROVISIONAL_SMALL_SAMPLE':'학습 통계'}.get(ev.get('source'),'설정값')
            self.evidence_text.configure(text=f'[{origin}] {name} {ev["measured"]:.2f}{unit} · 기준 {ev["threshold"]:.2f}',fg=GOLD)
            self.notice_expire=time.monotonic()+5
        elif ty=='voice_status':
            self._log(e['message'])
        elif ty=='voice_notice':
            self._log('음성 안내 요청: '+e['message'])
        elif ty=='report':
            report=e['report'];self.reports.append(report)
            detail=('동작 추적 · 자세 교정 생략' if report.get('feedback_scope')=='motion_only' else
                    '관찰된 구간만 교정' if report.get('feedback_scope')=='partial' else
                    '유지 시간 보고서' if report.get('kind')=='hold' else '관절 기준 평가')
            status='자세 오류 · 집계 제외' if not report.get('counted',True) else '자세 교정 필요' if report['issues'] else '관측 조건에서 오류 미검출' if report.get('form_status')=='no_detected_issue' else '부분 평가 / 교정 없음'
            count_label='유지' if report.get('kind')=='hold' else '집계 제외' if not report.get('counted',True) else str(report['rep'])+'회'
            summary=f"{report['exercise']} · {count_label} · {report['duration_sec']:.1f}초 · {detail} · {status} · 교정 알림 {len(report['issues'])}건"
            warn=bool(report['issues'])
            if report.get('kind')=='hold':
                current=report.get('form_status')
                status={'correction_needed':'자세 교정 필요','partial':'일부 관절 미측정',
                        'no_detected_issue':'관측된 자세 양호'}.get(current,'평가 보류')
                summary=f"플랭크 {report['duration_sec']:.1f}초 시점 · {status} · 이번 유지 중 교정 알림 {report.get('session_alert_count',len(report['issues']))}건"
                warn=current!='no_detected_issue'
            elif report['exercise']=='overhead_press' and report['issues']:
                summary+= ' · '+primary_issue(report['issues'])['message']
            self.dtw_text.configure(text=summary,fg=GOLD if warn else TEAL)
            self._log('반복 보고서: '+summary)
        elif ty=='record_started':
            self._log('로컬 녹화 저장 경로: '+e['path'])
        elif ty=='record_saved':
            res=e['result']
            self.record_mode=False
            self.record_btn.configure(text='●  녹화',fg=FG)
            if res:self._log(f'녹화 저장 완료 ({res["frames"]} 프레임): {res["landmarks"]}')
        elif ty=='warning':
            self._log('주의: '+e['message'])
            self.issue_text.configure(text=e['message'],fg=GOLD)
        elif ty=='record_error':
            self.record_mode=False
            self.record_btn.configure(text='●  녹화',fg=FG)
            self._log(e['message'])
        elif ty=='end_of_video':self._log('영상 분석 종료 · 영상 끝에 도달했습니다.')
        elif ty=='stopped':
            self.header_state.configure(text='●  분석 중지됨',fg=MUTED)
            self.start_btn.configure(state='normal')
            self.stop_btn.configure(state='disabled')
            self.record_btn.configure(state='disabled',text='●  녹화',fg=FG)
            self.limits_btn.configure(state='normal')
            self.file_btn.configure(state='normal')
            self.camera_btn.configure(state='normal')
            self.mirror_check.configure(state='normal')
            self.rotate_check.configure(state='normal')
            self.dataset_btn.configure(state='normal')
            self.mode_select.configure(state='readonly')
            self.record_mode=False
            self._log(f"종료 · 처리한 프레임 {e['frames']}개 · 완료 반복 {sum(r.get('counted',True) and r.get('kind')!='hold' for r in self.reports)}회")

    def _display_frame(self,frame,state,fps,class_name):
        self.last_state=state
        h,w=frame.shape[:2]
        # Tk reads all images only on main thread; discarded worker frames do not add UI latency.
        box_w=max(80,self.video_label.winfo_width()-20)
        box_h=max(80,self.video_label.winfo_height()-20)
        scale=min(box_w/w,box_h/h)
        from PIL import Image
        image=Image.fromarray(__import__('cv2').cvtColor(frame,__import__('cv2').COLOR_BGR2RGB))
        target=(max(1,int(w*scale)),max(1,int(h*scale)))
        image=image.resize(target,Image.Resampling.BILINEAR)
        self._photo=ImageTk.PhotoImage(image)
        self.video_label.configure(image=self._photo,text='')
        self.fps_label.configure(text=f'{fps:.1f} FPS   ·   {w}×{h}')
        counts=state.get('counts',{})
        idle=state['exercise']=='idle'
        n=sum(counts.get(k,0) for k in ('squat','overhead_press')) if idle else state.get('completed_reps',0)
        self.rep_number.configure(text=(f"{state.get('hold_sec',0):.0f}s" if state['exercise']=='plank' else f"{n:02d}"))
        self.rep_caption.configure(text='전체 완료 반복' if idle else '현재 운동 완료 반복 / 유지 시간')
        self.total_text.configure(text=f"스쿼트 {counts.get('squat',0)}회 · 프레스 {counts.get('overhead_press',0)}회")
        self.phase_text.configure(text=state.get('phase_label',state['phase']))
        progress=state.get('progress') or 0
        max_width=max(100,self.progress_canvas.winfo_width())
        self.progress_canvas.coords(self.progress_fill,0,0,min(1,progress)*max_width,8)
        feature={'squat':'knee_angle','plank':'body_line_angle','overhead_press':'elbow_angle'}.get(state['exercise'],'knee_angle')
        val=state['values'].get(feature)
        self.metric_text.configure(text=f"{FEATURE_LABEL.get(feature,feature)}: {val:.1f}°" if val is not None else '관절 측정 대기')
        if state['exercise']=='plank' and state['valid']:
            v=state['values']
            fields=[('기울기',max(v.get('head_heel_angle',0),v.get('body_horizontal_angle',0))),('무릎',v.get('knee_angle')),('위팔',90-v['upper_arm_error'] if 'upper_arm_error' in v else None)]
            self.metric_text.configure(text=' / '.join(f'{label} {value:.0f}°' if value is not None else f'{label} 미측정' for label,value in fields))
        view_label={'front':'정면','side':'측면','rear_or_oblique':'후면·사선','unknown':'불확실'}.get(state.get('view'),'불확실')
        self.side_text.configure(text=f"방향 추정: {view_label} · 운동: {EX_LABEL.get(state['exercise'],state['exercise'])}")
        status='관절 추적 정상' if state['valid'] and state.get('armed') else REASON_LABEL.get(state['reason'],state['reason'] or '준비 중')
        if state.get('feedback_scope')=='single_side' and state['valid'] and state.get('armed'):
            status+=' · 보이는 쪽만 평가'
        if state['exercise']=='plank' and state.get('feedback_scope')=='partial' and state['valid']:
            status+=' · 일부 관절 미측정'
        self.tracking_text.configure(text='입력 상태: '+status,fg=TEAL if state['valid'] else GOLD)
        if state['exercise']=='plank':
            self.notice_expire=0
            self.notice_priority=0
        if state.get('plank_form_status') and state['valid']:
            cues=state.get('plank_current_cues',[])
            text=primary_issue(cues)['message'] if cues else '일부 관절 미측정' if state['plank_form_status']=='partial' else '현재 플랭크 자세 양호'
            self.issue_text.configure(text=text,fg=GOLD if cues or state['plank_form_status']=='partial' else TEAL)
            self.evidence_text.configure(text='')
        elif (not state['valid'] or not state.get('armed')) and not self.notice_expire:
            self.issue_text.configure(text='평가 보류: '+status,fg=GOLD)
            self.evidence_text.configure(text='분류·촬영 방향·필요한 관절이 확인되면 평가합니다.')
            self.notice_expire=0
        elif state.get('feedback_scope')=='motion_only' and not self.notice_expire:
            self.issue_text.configure(text='보이는 팔로 동작 단계와 반복을 추적 중입니다.',fg=TEAL)
            self.evidence_text.configure(text='현재 각도에서는 좌우 균형·팔꿈치 펴짐 교정을 생략합니다.')
            self.notice_expire=0
        elif not self.notice_expire:
            self.issue_text.configure(text='플랭크 자세 교정 필요' if state.get('plank_active_issues') else '현재 새로운 교정 알림이 없습니다.',fg=GOLD if state.get('plank_active_issues') else TEAL)
            self.evidence_text.configure(text='')
        self.header_state.configure(text='● 프레스 지정 모드' if self.feedback_mode.get()=='프레스 지정' else '● 자동 운동 분류 중',fg=TEAL)
        route=state.get('routing',{})
        source={'MODEL_GEOMETRY':'모델 + 관절 분석','MOTION_CONTINUITY':'동작 연속 추적','SESSION_CONTINUITY':'운동 세션 유지','TRACKING_GRACE':'추적 일시 보류'}.get(route.get('source'))
        prefix='피드백: 프레스 지정 · 모델: ' if self.feedback_mode.get()=='프레스 지정' else '모델: '
        self.model_text.configure(text=prefix+class_name+((' · '+source) if source else ''))

    def _close(self):
        if self.closing:return
        if self.calibrating:
            messagebox.showinfo('분석 중','NPZ 분석이 끝난 뒤 종료해 주세요.')
            return
        self.closing=True
        if self.worker:self.worker.stop()
        self.header_state.configure(text='●  종료 처리 중',fg=GOLD)
        self._quit_when_stopped(time.monotonic()+7.)

    def _quit_when_stopped(self,deadline):
        if not self.worker or not self.worker.thread or not self.worker.thread.is_alive() or time.monotonic()>deadline:
            self.root.destroy()
        else:self.root.after(100,lambda:self._quit_when_stopped(deadline))


def main():
    p=argparse.ArgumentParser(description='True real-time webcam posture mapping desktop prototype')
    p.add_argument('--video',help='Optional video file to process using the same pipeline')
    a=p.parse_args()
    root=tk.Tk()
    App(root,default_video=a.video)
    root.mainloop()

if __name__=='__main__':main()
