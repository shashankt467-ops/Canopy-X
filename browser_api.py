"""Run Canopy's existing routes in a WebAssembly worker, without an HTTP server."""
import io
import numpy as np
from js import predictWeb
from pyodide.ffi import to_js
from werkzeug.datastructures import MultiDict
import analysis
from server import app


class PredictionNeeded(BaseException):
    """Pause feature extraction until the asynchronous web model has run."""


async def dispatch(request):
    predictions = []
    index = 0

    def predict(name, inputs):
        nonlocal index
        if index == len(predictions):
            raise PredictionNeeded(name, inputs)
        index += 1
        return predictions[index-1]

    analysis.predict = predict
    while True:
        index = 0
        body = request['body']
        if isinstance(body, list):
            body = MultiDict((k, v if isinstance(v, str) else
                              (io.BytesIO(v['bytes']), v['name'])) for k, v in body)
        try:
            response = app.test_client().open(request['url'], method=request['method'],
                data=body, content_type=request['contentType'] or None,
                headers={'X-Canopy': 'local'})
            return dict(status=response.status_code, headers=dict(response.headers),
                        body=response.get_data())
        except PredictionNeeded as needed:
            # Only media extraction needs asynchronous calls. Database writes follow extraction.
            name, inputs = needed.args
            outputs = await predictWeb(name, to_js(inputs.tobytes()), to_js(list(inputs.shape)))
            predictions.append([np.asarray(array).reshape(shape) for array, shape in outputs.to_py()])
