FROM python:3.11-slim
RUN useradd --create-home --uid 1000 cardinal
USER cardinal
WORKDIR /home/cardinal/app
ENV PATH="/home/cardinal/.local/bin:${PATH}" \
    CS329Z_LM_PROVIDER=lumen \
    CARDINAL_HOST=0.0.0.0
COPY --chown=cardinal pyproject.toml ./
COPY --chown=cardinal cs329z_hw1 ./cs329z_hw1
RUN python -m pip install --no-cache-dir .
COPY --chown=cardinal data/download.py data/source.json ./data/
RUN python data/download.py
COPY --chown=cardinal app.py outlook.py index.html ./
EXPOSE 7860
CMD ["python", "app.py"]
