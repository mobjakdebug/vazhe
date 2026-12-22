// SPDX-License-Identifier: GPL-3.0-or-later
// TinyASR stays in its own process; stdin/stdout are a private framed PCM protocol.
use std::io::{self, BufRead, Read, Write};
use std::path::Path;
use tinyasr::{Event, Models, Options, Session, Transcription, Word};

struct Turn<'a> {
    session: Session<'a>,
    committed: Vec<Word>,
    partial: Vec<Word>,
    // Keep the turn so FINISH can use TinyASR's finished-recording path. The
    // upstream demo uses Transcription for files rather than Session::finish:
    // it is a single optimized full-context pass and does not redo the live
    // streaming pass at end of speech.
    audio: Vec<f32>,
}

impl<'a> Turn<'a> {
    fn new(models: &'a Models) -> Self {
        // Match the upstream web demo's live worker (`BEAM = 1`). Streaming
        // decoding is greedy in either case; beam only affects the periodic
        // full-context refreshes, where beam 1 is the demo's fast default.
        let options = Options {
            beam: 1,
            ..Options::default()
        };
        Self {
            session: Session::new(models, &["fa"], options),
            committed: Vec::new(),
            partial: Vec::new(),
            audio: Vec::new(),
        }
    }

    fn collect(&mut self, events: Vec<Event>) {
        for event in events {
            match event {
                Event::Commit(words) => {
                    self.committed.extend(words);
                    self.partial.clear();
                }
                Event::Replace(words) => {
                    self.committed = words;
                    self.partial.clear();
                }
                Event::Partial { open, tail } => {
                    self.partial = open;
                    self.partial.extend(tail);
                }
                Event::Language(_) | Event::Eou { .. } => {}
            }
        }
    }

    fn text(&self) -> String {
        words_text(self.committed.iter().chain(&self.partial))
    }
}

fn words_text<'a>(words: impl Iterator<Item = &'a Word>) -> String {
    let mut out = String::new();
    for word in words {
        if !word.join && !out.is_empty() && !out.ends_with(' ') {
            out.push(' ');
        }
        out.push_str(&word.text);
    }
    out.replace('\r', " ").replace('\n', " ").trim().to_owned()
}

fn transcribe_finished(models: &Models, audio: &[f32]) -> String {
    let mut transcription = Transcription::new(models, &["fa"], 1);
    transcription.push(audio);
    transcription.finish();
    let words: Vec<Word> = transcription.flat_map(|words| words.into_iter()).collect();
    words_text(words.iter())
}

fn read_pcm(input: &mut impl Read, count: usize) -> io::Result<Vec<f32>> {
    if count > 2_000_000 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "audio frame is too large",
        ));
    }
    let byte_count = count
        .checked_mul(4)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "audio frame overflow"))?;
    let mut bytes = vec![0; byte_count];
    input.read_exact(&mut bytes)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn write_line(out: &mut impl Write, text: &str) -> io::Result<()> {
    writeln!(out, "{text}")?;
    out.flush()
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let asr = args.next().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "missing Persian TinyASR model path",
        )
    })?;
    let vad = args
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing Silero VAD path"))?;
    let mut models = Models::load_file(Path::new(&asr), Path::new(&vad)).map_err(|why| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("TinyASR model load failed: {why}"),
        )
    })?;
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(4);
    models.set_threads(threads);

    let stdin = io::stdin();
    // Keep a buffered reader around the locked stdin: read_line may buffer
    // bytes beyond the command newline, and those bytes can be binary PCM.
    let mut input = io::BufReader::new(stdin.lock());
    let stdout = io::stdout();
    let mut output = io::BufWriter::new(stdout.lock());
    write_line(&mut output, &format!("READY {}", tinyasr::version()))?;
    let mut turn = Turn::new(&models);
    let mut line = String::new();

    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            break;
        }
        let mut fields = line.split_whitespace();
        match fields.next().unwrap_or("") {
            "RESET" => {
                turn = Turn::new(&models);
                write_line(&mut output, "OK")?;
            }
            "PUSH" => {
                let count: usize = fields
                    .next()
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "missing sample count")
                    })?
                    .parse()?;
                let pcm = read_pcm(&mut input, count)?;
                turn.audio.extend_from_slice(&pcm);
                let events = turn.session.push(&pcm);
                turn.collect(events);
                write_line(&mut output, &turn.text())?;
            }
            "TRANSCRIBE" => {
                let count: usize = fields
                    .next()
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "missing sample count")
                    })?
                    .parse()?;
                let pcm = read_pcm(&mut input, count)?;
                let text = transcribe_finished(&models, &pcm);
                write_line(&mut output, &text)?;
                turn = Turn::new(&models);
            }
            "FINISH" => {
                // Do not call Session::finish here. That API is for a live
                // session and performs the streaming tail/EOU work again.
                // The upstream web demo's completed-audio path is the
                // chunked full-context Transcription iterator.
                let text = transcribe_finished(&models, &turn.audio);
                write_line(&mut output, &text)?;
                turn = Turn::new(&models);
            }
            "QUIT" => break,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "unknown TinyASR worker command",
                )
                .into());
            }
        }
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        let mut stderr = io::stderr().lock();
        let _ = writeln!(stderr, "{error}");
        std::process::exit(2);
    }
}
