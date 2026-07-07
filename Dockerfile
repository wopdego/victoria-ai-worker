FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

WORKDIR /

COPY requirements.txt /requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt

COPY handler.py /handler.py
COPY render_viralhits.py /render_viralhits.py
COPY render_image.py /render_image.py
COPY render_video.py /render_video.py

ENV PYTHONUNBUFFERED=1

CMD ["python", "-u", "/handler.py"]
