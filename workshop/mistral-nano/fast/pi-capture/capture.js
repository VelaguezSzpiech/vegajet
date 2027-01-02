import {writeFileSync} from "node:fs"
export default function(pi) {
 pi.on("before_provider_request",event=>{
 writeFileSync("../prompt.json",JSON.stringify(event.payload))
 return event.payload
 })
}
