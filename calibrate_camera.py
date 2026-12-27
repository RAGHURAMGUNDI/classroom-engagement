"""Floor calibration for one camera (needed before multi-camera fusion).

Put 6-8 tape marks on the floor or desk legs of an EMPTY classroom and measure each mark's
position with a tape: x = metres across the room from the left wall, y = metres from the board.

  # click the marks on one live frame (shown on screen only, never saved)
  python calibrate_camera.py --input rtsp://10.0.0.21/stream1
  # or, without a screen: give the pixel and room positions in a CSV (u_px,v_px,x_m,y_m)
  python calibrate_camera.py --pairs cam1_marks.csv

Prints the room_points block to paste under that camera in config.yaml, and the
leave-one-out error: how far (in metres) a mark NOT used for fitting lands. Aim for under
0.15 m; above 0.3 m fusion starts double counting (see VALIDATION_RESULTS, multi-camera).
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ceapp.research.fusion import calibration_report  # noqa: E402


def report(image_pts, room_pts) -> str:
    r = calibration_report(image_pts, room_pts)
    lines = ["room_points:",
             f"  image: {[[round(u, 1), round(v, 1)] for u, v in image_pts]}",
             f"  room: {[[round(x, 3), round(y, 3)] for x, y in room_pts]}",
             f"# {r['n_points']} marks; fit error {r['fit_rmse_m']:.3f} m; "
             + (f"leave-one-out error {r['loo_rmse_m']:.3f} m" if r["loo_rmse_m"] is not None
                else "use 5+ marks to get a leave-one-out error")]
    if r["loo_rmse_m"] is not None:
        lines.append("# OK for fusion" if r["loo_rmse_m"] < 0.15 else
                     "# borderline: re-measure or add marks" if r["loo_rmse_m"] < 0.3 else
                     "# TOO HIGH: fusion will double count; re-measure the marks")
    return "\n".join(lines)


def from_pairs(path):
    img, room = [], []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            img.append((float(r["u_px"]), float(r["v_px"])))
            room.append((float(r["x_m"]), float(r["y_m"])))
    return img, room


def from_clicks(source):
    import cv2
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"Could not read a frame from {source}")
    pts = []

    def click(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append((float(x), float(y)))
            cv2.circle(frame, (x, y), 6, (0, 0, 255), 2)
            cv2.putText(frame, str(len(pts)), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.namedWindow("calibrate: click the tape marks, then press q")
    cv2.setMouseCallback("calibrate: click the tape marks, then press q", click)
    while True:
        cv2.imshow("calibrate: click the tape marks, then press q", frame)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()
    del frame                                  # shown only; never written to disk
    room = []
    for i, _ in enumerate(pts, 1):
        x, y = input(f"Mark {i}: room position 'x y' in metres: ").split()
        room.append((float(x), float(y)))
    return pts, room


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--input", help="camera index, RTSP URL or file")
    g.add_argument("--pairs", help="CSV with u_px,v_px,x_m,y_m")
    a = ap.parse_args()
    img, room = from_pairs(a.pairs) if a.pairs else from_clicks(a.input)
    if len(img) < 4:
        sys.exit("Need at least 4 marks (6-8 recommended).")
    print(report(img, room))


if __name__ == "__main__":
    main()
